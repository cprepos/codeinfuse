"""
Test round-trip: code -> embeddings -> code

Explores whether we can decode embeddings back to code for:
1. CodeT5+ (encoder-decoder T5 variant)
2. UniXcoder (unified encoder-decoder with multiple modes)
"""

import torch
from transformers import AutoModel, AutoTokenizer, T5ForConditionalGeneration, RobertaTokenizer


def test_unixcoder_roundtrip():
    """
    UniXcoder has three modes:
    - encoder-only: embeddings (CLS token)
    - decoder-only: code completion
    - encoder-decoder: code generation conditioned on input
    """
    print("=" * 60)
    print("UniXcoder Round-trip Test")
    print("=" * 60)

    from unixcoder import UniXcoder

    device = "cuda" if torch.cuda.is_available() else "cpu"

    print(f"\nLoading UniXcoder...")
    model = UniXcoder("microsoft/unixcoder-base")
    model.to(device)

    # Test code samples
    code_samples = [
        "def fibonacci(n):\n    if n <= 1:\n        return n\n    return fibonacci(n-1) + fibonacci(n-2)",
        "def hello_world():\n    print('Hello, World!')",
        "class Calculator:\n    def add(self, a, b):\n        return a + b",
    ]

    print("\n" + "=" * 60)
    print("Test 1: Encoder mode - Get CLS embeddings")
    print("=" * 60)

    embeddings = []
    for code in code_samples:
        tokens_ids = model.tokenize([code], max_length=512, mode="<encoder-only>")
        source_ids = torch.tensor(tokens_ids).to(device)
        _, embedding = model(source_ids)
        embeddings.append(embedding)
        print(f"\nCode: {code[:50]}...")
        print(f"CLS embedding shape: {embedding.shape}")
        print(f"CLS embedding norm: {embedding.norm().item():.4f}")

    embeddings = torch.cat(embeddings, dim=0)

    # Cosine similarity
    embeddings_norm = torch.nn.functional.normalize(embeddings, p=2, dim=-1)
    sim_matrix = torch.mm(embeddings_norm, embeddings_norm.t())
    print("\nCosine similarity (CLS embeddings):")
    print("           fib    hello   calc")
    for i, name in enumerate(["fibonacci", "hello    ", "Calculator"]):
        print(f"{name}: {sim_matrix[i].cpu().detach().numpy()}")

    print("\n" + "=" * 60)
    print("Test 2: Encoder-Decoder mode - Generate from input")
    print("=" * 60)

    # UniXcoder encoder-decoder: given code, generate something
    # Let's test code summarization (code -> comment)
    for code in code_samples[:1]:
        print(f"\n--- Input code ---")
        print(code)

        tokens_ids = model.tokenize([code], max_length=512, mode="<encoder-decoder>")
        source_ids = torch.tensor(tokens_ids).to(device)

        # Generate
        prediction_ids = model.generate(source_ids, decoder_only=False, beam_size=3, max_length=128)
        predictions = model.decode(prediction_ids)

        print(f"\n--- Generated (encoder-decoder mode) ---")
        for pred in predictions[0]:
            print(f"  {pred}")

    print("\n" + "=" * 60)
    print("Test 3: Can we inject embeddings into decoder?")
    print("=" * 60)

    # The key question: can we bypass the encoder and inject our own embeddings?
    # Let's look at the model internals

    print("\nUniXcoder model structure:")
    print(f"  Type: {type(model.model)}")
    if hasattr(model.model, 'encoder'):
        print("  Has .encoder")
    if hasattr(model.model, 'decoder'):
        print("  Has .decoder")

    # Try to access encoder outputs and manipulate them
    code = code_samples[0]
    tokens_ids = model.tokenize([code], max_length=512, mode="<encoder-only>")
    source_ids = torch.tensor(tokens_ids).to(device)

    with torch.no_grad():
        # Get full hidden states (not just CLS)
        outputs = model.model(source_ids, output_hidden_states=True)
        if hasattr(outputs, 'last_hidden_state'):
            hidden = outputs.last_hidden_state
            print(f"\nFull encoder hidden: {hidden.shape}")

            # CLS is position 0
            cls_emb = hidden[:, 0, :]
            print(f"CLS embedding: {cls_emb.shape}")

            # Mean pool
            mean_emb = hidden.mean(dim=1)
            print(f"Mean embedding: {mean_emb.shape}")

    print("\n" + "=" * 60)
    print("UNIXCODER CONCLUSIONS")
    print("=" * 60)
    print("""
1. UniXcoder provides clean CLS embeddings (768d)
2. Has encoder-decoder mode but expects tokenized input, not raw embeddings
3. The decoder is part of unified RoBERTa, not separate T5-style decoder
4. To decode from embeddings, we'd need to:
   a) Replace encoder output with our embedding (repeated or unprojected)
   b) Or train a separate decoder conditioned on CLS/FSQ embedding

For FSQ unprojection, diffusion could:
   - Take 96d FSQ embedding as conditioning
   - Generate 768d CLS embedding (simpler)
   - Or generate full sequence of hidden states (harder but richer)
""")

    return embeddings


def test_codet5p_roundtrip():
    """
    CodeT5+ has encoder-decoder variants. Let's test if we can:
    1. Encode code to embeddings
    2. Use those embeddings to condition generation
    """
    print("=" * 60)
    print("CodeT5+ Round-trip Test")
    print("=" * 60)

    # Use the encoder-decoder variant (not the embedding-only one)
    model_name = "Salesforce/codet5p-220m"

    print(f"\nLoading {model_name}...")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = T5ForConditionalGeneration.from_pretrained(model_name)
    model.eval()

    if torch.cuda.is_available():
        model = model.cuda()
        device = "cuda"
    else:
        device = "cpu"

    # Test code samples
    code_samples = [
        "def fibonacci(n):\n    if n <= 1:\n        return n\n    return fibonacci(n-1) + fibonacci(n-2)",
        "def hello_world():\n    print('Hello, World!')",
        "class Calculator:\n    def add(self, a, b):\n        return a + b",
    ]

    print("\n" + "=" * 60)
    print("Test 1: Encode -> Get hidden states -> Generate")
    print("=" * 60)

    for code in code_samples:
        print(f"\n--- Original code ---")
        print(code)

        # Encode
        inputs = tokenizer(code, return_tensors="pt", max_length=256, truncation=True)
        inputs = {k: v.to(device) for k, v in inputs.items()}

        with torch.no_grad():
            # Get encoder hidden states
            encoder_outputs = model.encoder(**inputs)
            hidden_states = encoder_outputs.last_hidden_state

            print(f"\nEncoder hidden shape: {hidden_states.shape}")
            print(f"Encoder hidden mean: {hidden_states.mean():.4f}")
            print(f"Encoder hidden std: {hidden_states.std():.4f}")

            # Try to generate from encoder states
            # (This won't perfectly reconstruct, but shows what the model "remembers")
            generated = model.generate(
                encoder_outputs=encoder_outputs,
                attention_mask=inputs["attention_mask"],
                max_length=128,
                num_beams=1,
                do_sample=False,
            )

            decoded = tokenizer.decode(generated[0], skip_special_tokens=True)
            print(f"\n--- Generated from embeddings ---")
            print(decoded)

    print("\n" + "=" * 60)
    print("Test 2: Mean-pooled embedding quality")
    print("=" * 60)

    # Get mean-pooled embeddings (like our FSQ approach)
    embeddings = []
    for code in code_samples:
        inputs = tokenizer(code, return_tensors="pt", max_length=256, truncation=True)
        inputs = {k: v.to(device) for k, v in inputs.items()}

        with torch.no_grad():
            encoder_outputs = model.encoder(**inputs)
            hidden = encoder_outputs.last_hidden_state  # [1, seq, 768]

            # Mean pooling
            mask = inputs["attention_mask"].unsqueeze(-1).float()
            pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1)
            embeddings.append(pooled)

    embeddings = torch.cat(embeddings, dim=0)  # [3, 768]
    print(f"\nPooled embeddings shape: {embeddings.shape}")

    # Cosine similarity matrix
    embeddings_norm = torch.nn.functional.normalize(embeddings, p=2, dim=-1)
    sim_matrix = torch.mm(embeddings_norm, embeddings_norm.t())

    print("\nCosine similarity matrix:")
    print("           fib    hello   calc")
    for i, name in enumerate(["fibonacci", "hello    ", "Calculator"]):
        print(f"{name}: {sim_matrix[i].cpu().numpy()}")

    print("\n" + "=" * 60)
    print("Test 3: Can we condition on a SINGLE vector?")
    print("=" * 60)

    # The challenge: T5 expects sequence of hidden states, not single vector
    # We need to "unpool" our single vector back to a sequence

    code = code_samples[0]  # fibonacci
    inputs = tokenizer(code, return_tensors="pt", max_length=256, truncation=True)
    inputs = {k: v.to(device) for k, v in inputs.items()}

    with torch.no_grad():
        encoder_outputs = model.encoder(**inputs)
        hidden = encoder_outputs.last_hidden_state

        # Mean pool to single vector
        mask = inputs["attention_mask"].unsqueeze(-1).float()
        pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1)  # [1, 768]

        print(f"\nOriginal hidden: {hidden.shape}")
        print(f"Pooled vector: {pooled.shape}")

        # Try 1: Repeat the vector to make a "sequence"
        seq_len = hidden.shape[1]
        repeated = pooled.unsqueeze(1).repeat(1, seq_len, 1)  # [1, seq, 768]

        print(f"Repeated to: {repeated.shape}")

        # Create fake encoder outputs
        from transformers.modeling_outputs import BaseModelOutput
        fake_encoder_outputs = BaseModelOutput(last_hidden_state=repeated)

        # Generate from repeated vector
        generated = model.generate(
            encoder_outputs=fake_encoder_outputs,
            attention_mask=inputs["attention_mask"],
            max_length=128,
            num_beams=1,
            do_sample=False,
        )

        decoded = tokenizer.decode(generated[0], skip_special_tokens=True)
        print(f"\n--- Generated from SINGLE repeated vector ---")
        print(decoded)

        print("\n--- Original was ---")
        print(code)

    print("\n" + "=" * 60)
    print("CONCLUSIONS")
    print("=" * 60)
    print("""
1. CodeT5+ encoder-decoder CAN generate from encoder hidden states
2. But the decoder expects a SEQUENCE of hidden states, not a single vector
3. Mean pooling loses positional information - generation won't match
4. To properly decode from a single embedding, we need:
   a) Train a decoder that takes single vector input
   b) Use diffusion to generate the sequence of hidden states
   c) Train an "unpooling" network to predict sequence from single vector

The FSQ embedding is even more compressed (96d int8 vs 768d float).
Diffusion seems promising because:
   - It can model the distribution of hidden state sequences
   - Given a single conditioning vector, sample plausible sequences
   - Then feed to existing T5 decoder
""")


if __name__ == "__main__":
    import sys

    # Force CPU
    import os
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

    print("Running on CPU (GPUs busy)\n")

    # Run UniXcoder test first (has official decoder support)
    try:
        test_unixcoder_roundtrip()
    except Exception as e:
        print(f"UniXcoder test failed: {e}")
        print("You may need to download unixcoder.py from the repo")

    print("\n" * 2)

    # Run CodeT5+ test
    test_codet5p_roundtrip()
