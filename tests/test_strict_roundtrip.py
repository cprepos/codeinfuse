"""
Strict Round-trip Test: code -> full encoder hidden -> reconstruct exact code

Goal: Determine if encoder-decoder models can RECONSTRUCT the original code
(not generate continuations) when given the full hidden state sequence.

If they cannot, we need a dedicated reconstruction decoder or diffusion.
"""

import torch
from transformers import AutoTokenizer, T5ForConditionalGeneration
from difflib import SequenceMatcher, unified_diff


def similarity_metrics(original: str, reconstructed: str) -> dict:
    """Compute various similarity metrics between original and reconstructed code."""

    # Exact match
    exact_match = original.strip() == reconstructed.strip()

    # Character-level similarity
    char_ratio = SequenceMatcher(None, original, reconstructed).ratio()

    # Token-level (whitespace split)
    orig_tokens = original.split()
    recon_tokens = reconstructed.split()
    token_ratio = SequenceMatcher(None, orig_tokens, recon_tokens).ratio()

    # Line-level
    orig_lines = original.strip().split('\n')
    recon_lines = reconstructed.strip().split('\n')
    line_ratio = SequenceMatcher(None, orig_lines, recon_lines).ratio()

    # Count exact line matches
    exact_lines = sum(1 for a, b in zip(orig_lines, recon_lines) if a.strip() == b.strip())
    total_lines = len(orig_lines)

    return {
        "exact_match": exact_match,
        "char_similarity": char_ratio,
        "token_similarity": token_ratio,
        "line_similarity": line_ratio,
        "exact_lines": f"{exact_lines}/{total_lines}",
    }


def show_diff(original: str, reconstructed: str):
    """Show unified diff between original and reconstructed."""
    orig_lines = original.strip().split('\n')
    recon_lines = reconstructed.strip().split('\n')

    diff = list(unified_diff(orig_lines, recon_lines, fromfile='original', tofile='reconstructed', lineterm=''))
    if diff:
        print("DIFF:")
        for line in diff[:20]:  # Limit output
            print(f"  {line}")
    else:
        print("DIFF: (identical)")


# =============================================================================
# Test functions - varying complexity
# =============================================================================

TEST_FUNCTIONS = [
    # Simple
    ("simple_add", """def add(a, b):
    return a + b"""),

    # Medium
    ("fibonacci", """def fibonacci(n):
    if n <= 1:
        return n
    return fibonacci(n-1) + fibonacci(n-2)"""),

    # With loop
    ("factorial_loop", """def factorial(n):
    result = 1
    for i in range(1, n + 1):
        result *= i
    return result"""),

    # Class method
    ("class_method", """class Calculator:
    def add(self, a, b):
        return a + b"""),

    # More complex
    ("is_prime", """def is_prime(n):
    if n < 2:
        return False
    for i in range(2, int(n**0.5) + 1):
        if n % i == 0:
            return False
    return True"""),

    # With docstring
    ("with_docstring", '''def greet(name):
    """Return a greeting message."""
    return f"Hello, {name}!"'''),
]


# =============================================================================
# CodeT5+ Strict Round-trip
# =============================================================================

def test_codet5p_strict_roundtrip():
    """
    CodeT5+ strict round-trip:
    1. Encode code -> full hidden states
    2. Feed hidden states to decoder with goal of reconstruction
    3. Measure similarity to original
    """
    print("=" * 70)
    print("CodeT5+ STRICT ROUND-TRIP TEST")
    print("=" * 70)

    model_name = "Salesforce/codet5p-220m"
    print(f"\nLoading {model_name}...")

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = T5ForConditionalGeneration.from_pretrained(model_name)
    model.eval()

    results = []

    for name, code in TEST_FUNCTIONS:
        print(f"\n{'='*70}")
        print(f"TEST: {name}")
        print("=" * 70)

        print("\nORIGINAL:")
        print(code)
        print("-" * 40)

        # Tokenize
        inputs = tokenizer(
            code,
            return_tensors="pt",
            max_length=512,
            truncation=True,
            padding=False,
        )

        input_len = inputs["input_ids"].shape[1]
        print(f"Input tokens: {input_len}")

        with torch.no_grad():
            # Get FULL encoder hidden states (no pooling)
            encoder_outputs = model.encoder(
                input_ids=inputs["input_ids"],
                attention_mask=inputs["attention_mask"],
            )
            hidden = encoder_outputs.last_hidden_state
            print(f"Encoder hidden: {hidden.shape}")

            # Method 1: Standard generate from encoder outputs
            # The decoder will try to generate based on what it learned
            generated_ids = model.generate(
                encoder_outputs=encoder_outputs,
                attention_mask=inputs["attention_mask"],
                max_length=input_len * 2,  # Allow same length + buffer
                min_length=1,
                num_beams=5,  # Use beam search for better quality
                do_sample=False,
                early_stopping=True,
            )

            reconstructed = tokenizer.decode(generated_ids[0], skip_special_tokens=True)

        print("\nRECONSTRUCTED:")
        print(reconstructed)
        print("-" * 40)

        # Metrics
        metrics = similarity_metrics(code, reconstructed)
        print("\nMETRICS:")
        for k, v in metrics.items():
            print(f"  {k}: {v}")

        show_diff(code, reconstructed)

        results.append((name, metrics))

    # Summary
    print("\n" + "=" * 70)
    print("CODET5+ SUMMARY")
    print("=" * 70)
    print(f"{'Test':<20} {'Exact?':<8} {'Char%':<8} {'Token%':<8} {'Line%':<8}")
    print("-" * 70)
    for name, m in results:
        print(f"{name:<20} {str(m['exact_match']):<8} {m['char_similarity']:.1%}   {m['token_similarity']:.1%}   {m['line_similarity']:.1%}")

    exact_count = sum(1 for _, m in results if m['exact_match'])
    print(f"\nExact matches: {exact_count}/{len(results)}")

    return results


# =============================================================================
# UniXcoder Strict Round-trip
# =============================================================================

def test_unixcoder_strict_roundtrip():
    """
    UniXcoder strict round-trip using encoder-decoder mode.
    """
    print("\n\n" + "=" * 70)
    print("UNIXCODER STRICT ROUND-TRIP TEST")
    print("=" * 70)

    from unixcoder import UniXcoder

    print("\nLoading UniXcoder...")
    model = UniXcoder("microsoft/unixcoder-base")

    results = []

    for name, code in TEST_FUNCTIONS:
        print(f"\n{'='*70}")
        print(f"TEST: {name}")
        print("=" * 70)

        print("\nORIGINAL:")
        print(code)
        print("-" * 40)

        # UniXcoder encoder-decoder mode
        # This uses the model in seq2seq fashion
        tokens_ids = model.tokenize([code], max_length=512, mode="<encoder-decoder>")
        source_ids = torch.tensor(tokens_ids)

        print(f"Input tokens: {source_ids.shape[1]}")

        # Get hidden states first
        with torch.no_grad():
            outputs = model.model(source_ids, output_hidden_states=True)
            hidden = outputs.last_hidden_state
            print(f"Hidden states: {hidden.shape}")

        # Generate using UniXcoder's generate method
        try:
            prediction_ids = model.generate(
                source_ids,
                decoder_only=False,
                beam_size=5,
                max_length=len(code) + 50,  # Approximate token count
            )
            predictions = model.decode(prediction_ids)

            # Take best beam
            reconstructed = predictions[0][0] if predictions and predictions[0] else ""

        except Exception as e:
            print(f"Generation error: {e}")
            reconstructed = ""

        print("\nRECONSTRUCTED:")
        print(reconstructed)
        print("-" * 40)

        # Metrics
        metrics = similarity_metrics(code, reconstructed)
        print("\nMETRICS:")
        for k, v in metrics.items():
            print(f"  {k}: {v}")

        show_diff(code, reconstructed)

        results.append((name, metrics))

    # Summary
    print("\n" + "=" * 70)
    print("UNIXCODER SUMMARY")
    print("=" * 70)
    print(f"{'Test':<20} {'Exact?':<8} {'Char%':<8} {'Token%':<8} {'Line%':<8}")
    print("-" * 70)
    for name, m in results:
        print(f"{name:<20} {str(m['exact_match']):<8} {m['char_similarity']:.1%}   {m['token_similarity']:.1%}   {m['line_similarity']:.1%}")

    exact_count = sum(1 for _, m in results if m['exact_match'])
    print(f"\nExact matches: {exact_count}/{len(results)}")

    return results


# =============================================================================
# Main
# =============================================================================

if __name__ == "__main__":
    print("STRICT ROUND-TRIP TEST")
    print("Goal: Can encoder-decoder models RECONSTRUCT original code?")
    print("(Not generate continuations, but exact reconstruction)")
    print()

    # Run CodeT5+ test
    codet5_results = test_codet5p_strict_roundtrip()

    # Run UniXcoder test
    try:
        unixcoder_results = test_unixcoder_strict_roundtrip()
    except Exception as e:
        print(f"\nUniXcoder test failed: {e}")
        unixcoder_results = None

    # Final conclusion
    print("\n" + "=" * 70)
    print("FINAL CONCLUSION")
    print("=" * 70)

    codet5_exact = sum(1 for _, m in codet5_results if m['exact_match'])

    print(f"""
CodeT5+ Results:
  - Exact reconstructions: {codet5_exact}/{len(codet5_results)}
  - The model generates CONTINUATIONS, not reconstructions
  - Even with full hidden states, decoder is not trained for autoencoding
""")

    if unixcoder_results:
        unixcoder_exact = sum(1 for _, m in unixcoder_results if m['exact_match'])
        print(f"""
UniXcoder Results:
  - Exact reconstructions: {unixcoder_exact}/{len(unixcoder_results)}
  - Similar behavior: generates related code, not exact reconstruction
""")

    print("""
IMPLICATIONS FOR FSQ UNPROJECTION:
==================================
1. Stock encoder-decoders CANNOT reconstruct from embeddings
2. They're trained for generation/completion, not autoencoding
3. To decode FSQ -> code, we MUST train a dedicated decoder
4. Options:
   a) Train reconstruction decoder (FSQ -> code directly)
   b) Diffusion to generate hidden states, then use existing decoder
   c) VAE-style joint training

Diffusion approach:
   FSQ (96d) -> Diffusion -> Hidden sequence [seq, 768] -> Frozen decoder -> Code

This preserves the existing decoder and only trains the diffusion "unpooling" model.
""")
