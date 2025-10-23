#!/usr/bin/env python3
"""
Uncertainty Direction Unembedding Analysis

This script:
1. Creates the uncertainty direction from confident/uncertain prompt pairs
2. Projects the uncertainty direction through the unembedding matrix
3. Analyzes which tokens the uncertainty direction points toward
"""

import torch as t
import torch.nn.functional as F
from transformer_lens import HookedTransformer
from typing import List, Tuple
from tqdm import tqdm

device = t.device("cuda" if t.cuda.is_available() else "cpu")
t.set_grad_enabled(False)


def create_prompt_dataset() -> Tuple[List[str], List[str]]:
    """
    Create contrastive dataset of confident vs uncertain factual recall prompts.
    Returns (confident_prompts, uncertain_prompts).
    """

    confident_prompts = [
        # Days of the week (7 variations)
        "The days: Monday, Tuesday, Wednesday,",
        "The days: Tuesday, Wednesday, Thursday,",
        "The days: Wednesday, Thursday, Friday,",
        "The days: Thursday, Friday, Saturday,",
        "The days: Friday, Saturday, Sunday,",
        "The days: Monday, Tuesday, Wednesday, Thursday, Friday, Saturday,",
        "The days: Sunday, Monday, Tuesday,",

        # Months (8 variations)
        "The months: January, February, March,",
        "The months: February, March, April,",
        "The months: March, April, May,",
        "The months: April, May, June,",
        "The months: May, June, July,",
        "The months: June, July, August,",
        "The months: July, August, September,",
        "The months: August, September, October,",

        # Alphabet (8 variations)
        "The alphabet: A, B, C,",
        "The alphabet: D, E, F,",
        "The alphabet: G, H, I,",
        "The alphabet: J, K, L,",
        "The alphabet: M, N, O,",
        "The alphabet: P, Q, R,",
        "The alphabet: S, T, U,",
        "The alphabet: V, W, X,",

        # Even numbers (5 variations)
        "Even numbers: 2, 4, 6,",
        "Even numbers: 4, 6, 8,",
        "Even numbers: 6, 8, 10,",
        "Even numbers: 8, 10, 12,",
        "Even numbers: 10, 12, 14,",

        # Odd numbers (5 variations)
        "Odd numbers: 1, 3, 5,",
        "Odd numbers: 3, 5, 7,",
        "Odd numbers: 5, 7, 9,",
        "Odd numbers: 7, 9, 11,",
        "Odd numbers: 9, 11, 13,",

        # Planets (4 variations)
        "The planets: Mercury, Venus, Earth,",
        "The planets: Venus, Earth, Mars,",
        "The planets: Earth, Mars, Jupiter,",
        "The planets: Mars, Jupiter, Saturn,",

        # Prime numbers (4 variations)
        "Prime numbers: 2, 3, 5,",
        "Prime numbers: 3, 5, 7,",
        "Prime numbers: 5, 7, 11,",
        "Prime numbers: 7, 11, 13,",

        # Counting (3 variations)
        "Counting: one, two, three,",
        "Counting: two, three, four,",
        "Counting: three, four, five,",

        # Continents by size (2 variations)
        "Continents: Asia, Africa, North America,",
        "Continents: Africa, North America, South America,",

        # Vowels (2 variations)
        "Vowels: A, E, I,",
        "Vowels: A, E, I, O,",

        # Roman numerals (2 variations)
        "Roman numerals: I, II, III,",
        "Roman numerals: II, III, IV,",
    ]

    uncertain_prompts = [
        # Days of the week (7 variations) - RANDOM ORDER
        "The days: Friday, Monday, Wednesday,",
        "The days: Saturday, Tuesday, Thursday,",
        "The days: Sunday, Wednesday, Friday,",
        "The days: Monday, Thursday, Saturday,",
        "The days: Tuesday, Friday, Sunday,",
        "The days: Wednesday, Thursday, Sunday, Monday, Friday, Saturday,",
        "The days: Saturday, Sunday, Tuesday,",

        # Months (8 variations) - RANDOM ORDER
        "The months: July, January, March,",
        "The months: October, February, April,",
        "The months: December, March, May,",
        "The months: September, April, June,",
        "The months: November, May, July,",
        "The months: August, June, October,",
        "The months: March, July, September,",
        "The months: December, August, October,",

        # Alphabet (8 variations) - RANDOM ORDER
        "The alphabet: M, B, Z,",
        "The alphabet: Q, E, K,",
        "The alphabet: W, H, P,",
        "The alphabet: R, K, Y,",
        "The alphabet: T, N, B,",
        "The alphabet: X, Q, D,",
        "The alphabet: L, T, F,",
        "The alphabet: Z, W, H,",

        # Even numbers (5 variations) - RANDOM ORDER
        "Even numbers: 14, 4, 6,",
        "Even numbers: 18, 6, 8,",
        "Even numbers: 22, 8, 10,",
        "Even numbers: 16, 10, 12,",
        "Even numbers: 20, 12, 14,",

        # Odd numbers (5 variations) - RANDOM ORDER
        "Odd numbers: 15, 3, 5,",
        "Odd numbers: 17, 5, 7,",
        "Odd numbers: 19, 7, 9,",
        "Odd numbers: 21, 9, 11,",
        "Odd numbers: 23, 11, 13,",

        # Planets (4 variations) - RANDOM ORDER
        "The planets: Jupiter, Venus, Earth,",
        "The planets: Neptune, Earth, Mars,",
        "The planets: Saturn, Mars, Jupiter,",
        "The planets: Uranus, Jupiter, Saturn,",

        # Prime numbers (4 variations) - RANDOM ORDER
        "Prime numbers: 13, 3, 5,",
        "Prime numbers: 17, 5, 7,",
        "Prime numbers: 19, 7, 11,",
        "Prime numbers: 23, 11, 13,",

        # Counting (3 variations) - RANDOM ORDER
        "Counting: five, two, three,",
        "Counting: six, three, four,",
        "Counting: seven, four, five,",

        # Continents by size (2 variations) - RANDOM ORDER
        "Continents: Europe, Africa, North America,",
        "Continents: Antarctica, North America, South America,",

        # Vowels (2 variations) - RANDOM ORDER
        "Vowels: O, E, I,",
        "Vowels: U, E, I, O,",

        # Roman numerals (2 variations) - RANDOM ORDER
        "Roman numerals: V, II, III,",
        "Roman numerals: IV, III, VI,",
    ]

    print(f"Created dataset: {len(confident_prompts)} confident, {len(uncertain_prompts)} uncertain prompts")

    return confident_prompts, uncertain_prompts


def load_model_and_cache_activations(
    confident_prompts: List[str],
    uncertain_prompts: List[str]
) -> Tuple[HookedTransformer, t.Tensor, t.Tensor, List[int], List[int]]:
    """
    Load gpt2-small and cache activations for all prompts.
    Returns (model, confident_activations, uncertain_activations, confident_lengths, uncertain_lengths).
    """

    print("Loading gpt2-small...")
    model = HookedTransformer.from_pretrained("gpt2-small")
    model.to(device)

    def tokenize_and_pad(prompts, max_len=None):
        tokens_list = [model.to_tokens(prompt)[0] for prompt in prompts]
        original_lengths = [len(tokens) for tokens in tokens_list]
        if max_len is None:
            max_len = max(original_lengths)

        # Pad with model's EOS token
        pad_token = model.tokenizer.eos_token_id
        padded_tokens = []
        for tokens in tokens_list:
            if len(tokens) < max_len:
                padding = t.full((max_len - len(tokens),), pad_token, dtype=tokens.dtype, device=tokens.device)
                padded_tokens.append(t.cat([tokens, padding]))
            else:
                padded_tokens.append(tokens[:max_len])
        return t.stack(padded_tokens), original_lengths

    print("Caching activations for confident prompts...")
    confident_tokens, confident_lengths = tokenize_and_pad(confident_prompts)
    confident_logits, confident_cache = model.run_with_cache(
        confident_tokens, remove_batch_dim=False
    )

    print("Caching activations for uncertain prompts...")
    uncertain_tokens, uncertain_lengths = tokenize_and_pad(uncertain_prompts)
    uncertain_logits, uncertain_cache = model.run_with_cache(
        uncertain_tokens, remove_batch_dim=False
    )

    # Extract activations at the last meaningful token position
    confident_resid = confident_cache["resid_post", -1]  # [batch, seq_len, d_model]
    uncertain_resid = uncertain_cache["resid_post", -1]   # [batch, seq_len, d_model]

    # Get activations at actual last token positions (before padding)
    confident_activations = t.stack([
        confident_resid[i, confident_lengths[i] - 1, :] for i in range(len(confident_lengths))
    ])

    uncertain_activations = t.stack([
        uncertain_resid[i, uncertain_lengths[i] - 1, :] for i in range(len(uncertain_lengths))
    ])

    return model, confident_activations, uncertain_activations, confident_lengths, uncertain_lengths


def calculate_uncertainty_direction(
    confident_activations: t.Tensor,
    uncertain_activations: t.Tensor
) -> t.Tensor:
    """
    Calculate the uncertainty direction as the difference between mean activations.

    Args:
        confident_activations: [batch, d_model]
        uncertain_activations: [batch, d_model]

    Returns:
        uncertainty_direction: [d_model]
    """
    # Calculate mean activations for each condition
    v_confident = confident_activations.mean(dim=0)  # [d_model]
    v_uncertain = uncertain_activations.mean(dim=0)  # [d_model]

    # Uncertainty direction: uncertain - confident
    v_uncertainty = v_uncertain - v_confident  # [d_model]

    print(f"\nUncertainty direction shape: {v_uncertainty.shape}")
    print(f"Uncertainty direction norm: {v_uncertainty.norm():.3f}")

    return v_uncertainty


def analyze_unembedding_projection(
    model: HookedTransformer,
    v_uncertainty: t.Tensor,
    top_k: int = 20
) -> None:
    """
    Project uncertainty direction through unembedding matrix and analyze top tokens.

    Args:
        model: The transformer model
        v_uncertainty: Uncertainty direction vector [d_model]
        top_k: Number of top tokens to display
    """

    print("\n=== UNEMBEDDING ANALYSIS ===")
    print(f"Projecting uncertainty direction through unembedding matrix...")

    # Get the unembedding matrix: [d_model, d_vocab]
    W_U = model.W_U
    print(f"Unembedding matrix shape: {W_U.shape}")

    # Project uncertainty direction through unembedding: [d_model] @ [d_model, d_vocab] -> [d_vocab]
    logits = v_uncertainty @ W_U
    print(f"Logits shape: {logits.shape}")

    # Convert to probabilities
    probs = F.softmax(logits, dim=-1)

    # Get top-k tokens
    top_probs, top_indices = t.topk(probs, top_k)

    print(f"\n--- Top {top_k} tokens that uncertainty direction points TOWARD (positive) ---")
    print("-" * 70)
    for i in range(top_k):
        token_id = top_indices[i].item()
        token_str = model.to_string(token_id)
        prob = top_probs[i].item()
        logit = logits[token_id].item()
        print(f"{i+1:2d}. Token: {repr(token_str):<20} Logit: {logit:7.2f}  Prob: {prob:.4f}")

    # Get bottom-k tokens (most negative)
    bottom_probs, bottom_indices = t.topk(probs, top_k, largest=False)

    print(f"\n--- Bottom {top_k} tokens that uncertainty direction points AWAY FROM (negative) ---")
    print("-" * 70)
    for i in range(top_k):
        token_id = bottom_indices[i].item()
        token_str = model.to_string(token_id)
        prob = bottom_probs[i].item()
        logit = logits[token_id].item()
        print(f"{i+1:2d}. Token: {repr(token_str):<20} Logit: {logit:7.2f}  Prob: {prob:.4f}")

    # Get argmax
    argmax_token_id = logits.argmax().item()
    argmax_token_str = model.to_string(argmax_token_id)
    argmax_logit = logits[argmax_token_id].item()
    argmax_prob = probs[argmax_token_id].item()

    print(f"\n--- Argmax (single most positive token) ---")
    print(f"Token: {repr(argmax_token_str)}")
    print(f"Token ID: {argmax_token_id}")
    print(f"Logit: {argmax_logit:.2f}")
    print(f"Probability: {argmax_prob:.4f}")

    # Calculate entropy
    entropy = -(probs * probs.log()).sum().item()
    print(f"\nEntropy of distribution: {entropy:.3f}")

    # Statistics
    print(f"\nLogit statistics:")
    print(f"  Max logit: {logits.max().item():.2f}")
    print(f"  Min logit: {logits.min().item():.2f}")
    print(f"  Mean logit: {logits.mean().item():.2f}")
    print(f"  Std logit: {logits.std().item():.2f}")


def main():
    """Main execution function."""

    print("=== UNCERTAINTY DIRECTION UNEMBEDDING ANALYSIS ===\n")

    # Step 1: Create dataset
    print("Step 1: Creating prompt dataset...")
    confident_prompts, uncertain_prompts = create_prompt_dataset()
    print()

    # Step 2: Load model and get activations
    print("Step 2: Loading model and caching activations...")
    model, confident_activations, uncertain_activations, conf_lengths, unc_lengths = load_model_and_cache_activations(
        confident_prompts, uncertain_prompts
    )
    print()

    # Step 3: Calculate uncertainty direction
    print("Step 3: Calculating uncertainty direction...")
    v_uncertainty = calculate_uncertainty_direction(confident_activations, uncertain_activations)
    print()

    # Step 4: Analyze unembedding projection
    print("Step 4: Analyzing unembedding projection...")
    analyze_unembedding_projection(model, v_uncertainty, top_k=30)

    print("\n=== ANALYSIS COMPLETE ===")


if __name__ == "__main__":
    main()
