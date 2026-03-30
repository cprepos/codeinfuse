"""
Test full round-trip: function -> full encoder hidden states -> function

No pooling, no compression - just encode and decode.
"""

import torch
from transformers import AutoTokenizer, T5ForConditionalGeneration


def test_full_roundtrip():
    print("=" * 60)
    print("Full Round-trip: code -> encoder hidden -> code")
    print("=" * 60)

    model_name = "Salesforce/codet5p-220m"
    print(f"\nLoading {model_name}...")

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = T5ForConditionalGeneration.from_pretrained(model_name)
    model.eval()

    code_samples = [
        "def fibonacci(n):\n    if n <= 1:\n        return n\n    return fibonacci(n-1) + fibonacci(n-2)",
        "def hello_world():\n    print('Hello, World!')",
        "class Calculator:\n    def add(self, a, b):\n        return a + b",
        "def factorial(n):\n    if n == 0:\n        return 1\n    return n * factorial(n-1)",
        "def is_prime(n):\n    if n < 2:\n        return False\n    for i in range(2, int(n**0.5) + 1):\n        if n % i == 0:\n            return False\n    return True",
    ]

    print("\n" + "=" * 60)
    print("Encode -> Full Hidden States -> Decode")
    print("=" * 60)

    for code in code_samples:
        print(f"\n{'='*60}")
        print("ORIGINAL:")
        print(code)
        print("-" * 40)

        # Encode
        inputs = tokenizer(code, return_tensors="pt", max_length=256, truncation=True)

        with torch.no_grad():
            # Get encoder hidden states (full sequence, no pooling)
            encoder_outputs = model.encoder(**inputs)
            hidden = encoder_outputs.last_hidden_state

            print(f"Encoder hidden: {hidden.shape}")

            # Generate from the FULL encoder hidden states
            generated = model.generate(
                encoder_outputs=encoder_outputs,
                attention_mask=inputs["attention_mask"],
                max_length=len(inputs["input_ids"][0]) + 50,  # Allow some extra
                num_beams=1,
                do_sample=False,
            )

            decoded = tokenizer.decode(generated[0], skip_special_tokens=True)

        print("RECONSTRUCTED:")
        print(decoded)

        # Check similarity
        original_tokens = set(code.split())
        decoded_tokens = set(decoded.split())
        overlap = len(original_tokens & decoded_tokens) / max(len(original_tokens), 1)
        print(f"\nToken overlap: {overlap:.1%}")


def test_unixcoder_full_roundtrip():
    print("\n\n" + "=" * 60)
    print("UniXcoder Full Round-trip")
    print("=" * 60)

    from unixcoder import UniXcoder

    model = UniXcoder("microsoft/unixcoder-base")

    code_samples = [
        "def fibonacci(n):\n    if n <= 1:\n        return n\n    return fibonacci(n-1) + fibonacci(n-2)",
        "def hello_world():\n    print('Hello, World!')",
        "def factorial(n):\n    if n == 0:\n        return 1\n    return n * factorial(n-1)",
    ]

    for code in code_samples:
        print(f"\n{'='*60}")
        print("ORIGINAL:")
        print(code)
        print("-" * 40)

        # Encode in encoder-only mode to get hidden states
        tokens_ids = model.tokenize([code], max_length=512, mode="<encoder-only>")
        source_ids = torch.tensor(tokens_ids)

        with torch.no_grad():
            # Get full hidden states
            outputs = model.model(source_ids, output_hidden_states=True)
            hidden = outputs.last_hidden_state
            print(f"Encoder hidden: {hidden.shape}")

            # UniXcoder decoder-only mode for generation
            # We need to use it differently - it's not a true encoder-decoder

            # Try: use the hidden states to condition generation
            # UniXcoder's generate expects token ids, not hidden states directly

            # Let's see what the model structure looks like
            print(f"Model type: {type(model.model)}")

        # UniXcoder approach: use encoder-decoder mode
        tokens_ids = model.tokenize([code], max_length=512, mode="<encoder-decoder>")
        source_ids = torch.tensor(tokens_ids)

        try:
            prediction_ids = model.generate(source_ids, decoder_only=False, beam_size=3, max_length=128)
            predictions = model.decode(prediction_ids)
            print("GENERATED (encoder-decoder mode):")
            for pred in predictions[0][:3]:
                print(f"  {pred}")
        except Exception as e:
            print(f"Generation failed: {e}")


if __name__ == "__main__":
    print("Running on CPU\n")

    test_full_roundtrip()

    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print("""
CodeT5+ with full encoder hidden states:
- Does NOT reconstruct the original code
- Instead generates CONTINUATIONS/VARIATIONS
- This is by design: T5 is trained for seq2seq tasks, not autoencoding

To get true reconstruction, we'd need:
1. Train an autoencoder (encoder that reconstructs input)
2. Or use diffusion to model the distribution of hidden states
3. Or train a separate decoder head for reconstruction

The encoder hidden states contain the INFO, but the decoder
is trained to generate NEW code, not reconstruct.
""")
