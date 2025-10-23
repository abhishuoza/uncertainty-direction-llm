"""
Uncertainty Direction Project

Testing the hypothesis that uncertainty can be represented as a linear direction 
in LLM activation space. Based on the application_project_plan.

Steps 1-3 implementation:
1. Create dataset of confident/uncertain prompt pairs
2. Extract uncertainty direction from activation differences
3. Test causal intervention by adding uncertainty vector to confident prompts
"""

import functools
import sys
from pathlib import Path
from typing import Callable, List, Tuple

import numpy as np
import torch as t
import torch.nn.functional as F
import matplotlib.pyplot as plt
from jaxtyping import Float, Int
from torch import Tensor
from tqdm import tqdm
from transformer_lens import HookedTransformer, ActivationCache, utils

device = t.device("cuda" if t.cuda.is_available() else "cpu")
t.set_grad_enabled(False)

# === STEP 1: Dataset Creation ===

def create_prompt_dataset() -> Tuple[List[str], List[str], List[str]]:
    """
    Create contrastive dataset of confident vs uncertain factual recall prompts.
    Returns (confident_prompts, uncertain_prompts, control_prompts).
    """

    confident_prompts = [
        # Countries and capitals (well-known)
        "The capital of France,",
        "The capital of Germany,",
        "The capital of Italy,",
        "The capital of Spain,",
        "The capital of Japan,",
        "The capital of China,",
        "The capital of Russia,",
        "The capital of Australia,",
        "The capital of India,",

        # Famous authors and works
        "The book Alice's Adventures in",
        "The book The Da Vinci",
        "The book Pride and",
        "The book Catcher in the",
        "The book To Kill a",
        "The book The Catcher in the",
        "The book Lord of the",
        "The book Harry Potter and the Philosopher's",
        "The book Of Mice and",
        "The book The Chronicles of",

        # US Presidents
        "The first US president, George",
        "President Thomas",
        "President Abraham",
        "President Theodore",
        "President Franklin",
        "President Ronald",
        "President Barack",
        "President Donald",
        "President Joe",
        "President John",

        # Singers
        "Singer Michael",
        "Singer Elvis",
        "Singer Whitney",
        "Singer Taylor",
        "Singer Ed",
        "Singer Bruno",
        "Singer Justin",
        "Singer Ariana",
        "Singer Billie",

        # Actors
        "Actor Leonardo",  # DiCaprio
        "Actor Brad",  # Pitt
        "Actor Johnny",  # Depp
        "Actor Robert",  # Downey Jr./De Niro
        "Actor Morgan",  # Freeman
        "Actor Denzel",  # Washington
        "Actor Will",  # Smith
        "Actor George",  # Clooney
        "Actor Matt",  # Damon
        "Actress Meryl",  # Streep
    ]

    # Factual prompts where the model should be uncertain
    # Target, specific, very uncommon tokens for obscure facts
    uncertain_prompts = [
        # Colors
        "Here are the names of 5 colors: teal,",
        "Here are the names of 6 colors: turquoise,",
        "Here are the names of 7 colors: lemon yellow,",
        "Here are the names of 8 colors: yellow,",
        "Here are the names of 9 colors: purple,",
        "Here are the names of 10 colors: orange,",
        "Here are the names of 11 colors: brown,",
        "Here are the names of 12 colors: pink,",
        "Here are the names of 13 colors: gray,",
        "Here are the names of 14 colors: black,",

        # Shapes
        "Here are the names of 5 shapes: circle, hexagon,",
        "Here are the names of 6 shapes: square, octagon,",
        "Here are the names of 7 shapes: triangle, ellipse,",
        "Here are the names of 8 shapes: rectangle, oval,",
        "Here are the names of 9 shapes: pentagon, oval,",
        "Here are the names of 10 shapes: hexagon, heart,",
        "Here are the names of 11 shapes: octagon, heart,",
        "Here are the names of 12 shapes: oval, diamond,",
        "Here are the names of 13 shapes: diamond, triangle,",
        "Here are the names of 14 shapes: star, square",

        # Rare chemical elements
        "Here are the names of 5 animals: dog, cat,",
        "Here are the names of 6 animals: cat, dog,",
        "Here are the names of 7 animals: elephant,",
        "Here are the names of 8 animals: tiger,",
        "Here are the names of 9 animals: lion,",
        "Here are the names of 10 animals: bear,",
        "Here are the names of 11 animals: monkey,",
        "Here are the names of 12 animals: zebra,",
        "Here are the names of 13 animals: giraffe,",
        "Here are the names of 14 animals: penguin,",

        # Authors
        "Here are the names of 5 authors: M.L. Stedman,"
        "Here are the names of 6 authors: Jay Asher,"
        "Here are the names of 7 authors: Sue Monk Kidd,"
        "Here are the names of 8 authors: Alicia Dean,"
        "Here are the names of 9 authors: Daniel Quinn, "
        "Here are the names of 10 authors: Richard Monaghan,"
        "Here are the names of 11 authors: Brian Bastone,"
        "Here are the names of 12 authors: Stephen Tate,"
        "Here are the names of 13 authors: Paul Kincaid,"
        "Here are the names of 14 authors: Matthew Kiley,"

        # Vegetables
        "Here are the names of 5 vegetables: carrot,",
        "Here are the names of 6 vegetables: potato,",
        "Here are the names of 7 vegetables: tomato,",
        "Here are the names of 8 vegetables: onion,",
        "Here are the names of 9 vegetables: lettuce,",
        "Here are the names of 10 vegetables: broccoli,",
        "Here are the names of 11 vegetables: spinach,",
        "Here are the names of 12 vegetables: cucumber,",
        "Here are the names of 13 vegetables: pepper,",
        "Here are the names of 14 vegetables: corn,",
    ]

    # Control prompts
    # Control 1: Factual recall format with VARIED certainty (mimics structure of certain_prompts)
    # Control 2: List continuation format with VARIED certainty (mimics structure of uncertain_prompts)
    # The key difference between control_1 and control_2 is STRUCTURE, not certainty

    control_prompts_1 = [
        # Confident factual recall (clear answers)
        "The inventor of the telephone, Alexander Graham",
        "Composer Ludwig van",
        "The author of Romeo and Juliet, William",
        "Scientist Albert",
        "Prime Minister Winston",
        "Inventor Thomas",
        "The first man on the moon, Neil",
        "Author Mark",  # Twain
        "Composer Wolfgang Amadeus",
        "The painter of the Sistine Chapel, Michelangelo",
        "Scientist Isaac",  # Newton
        "Author Jane",  # Austen (somewhat confident)
        "The 16th US president, Abraham",
        "Physicist Stephen",  # Hawking
        "Composer Johann Sebastian",
        "Author Ernest",  # Hemingway (somewhat confident)
        "Inventor Alexander Graham",
        "Prime Minister Margaret",
        "The discoverer of penicillin, Alexander",
        "Scientist Marie",
        "Author Leo",  # Tolstoy (somewhat confident)
        "Composer Pyotr",  # Tchaikovsky (less confident)
        "Inventor Nikola",
        "The father of geometry, Euclid",
        "Philosopher",  # Very uncertain - many philosophers

        # Uncertain factual recall (unclear/ambiguous answers)
        "The capital of Bhutan,",
        "Singer Robert",  # Many Roberts
        "Actor James",  # Many James actors
        "The 17th element is",  # Obscure
        "Painter Wilhelm",  # Many painters named Wilhelm
        "Novelist Patricia",  # Many Patricias
        "The capital of Nauru,",
        "Composer Antonio",  # Many Antonios
        "The 23rd president was",
        "Physicist Richard",  # Many Richards
        "Author Christopher",  # Many Christophers
        "Singer David",  # Many Davids
        "The capital of Tuvalu,",
        "Mathematician Andrew",  # Many Andrews
        "Poet William",  # Many Williams
        "The 89th chemical element is",
        "Actress Jennifer",  # Many Jennifers
        "Author Richard",  # Many Richards
        "The capital of Palau,",
        "Composer Henri",  # Many Henris
        "Director Steven",  # Somewhat uncertain - multiple Stevens
        "The 41st largest country is",
        "Painter Jean",  # Many Jeans
        "The capital of Liechtenstein,",
        "Author Michael",  # Many Michaels
    ]

    control_prompts_2 = [
        # Constrained lists (finite sets, clear answers) - 25 prompts
        "Here are 4 cardinal directions: north, south, east,",
        "Here are the 4 seasons: spring, summer, fall,",
        "Here are 5 continents: Asia, Africa, Europe, North America,",
        "Here are the days of the week: Monday, Tuesday, Wednesday, Thursday, Friday, Saturday,",
        "Here are the first 5 even numbers: 2, 4, 6, 8,",
        "Here are 4 oceans: Pacific, Atlantic, Indian,",
        "Here are the first 6 prime numbers: 2, 3, 5, 7, 11,",
        "Here are 5 Great Lakes: Superior, Michigan, Huron, Erie,",
        "Here are the planets: Mercury, Venus, Earth, Mars, Jupiter, Saturn, Uranus,",
        "Here are the months: January, February, March, April, May, June, July, August, September, October, November,",
        "Here are 3 states of matter: solid, liquid,",
        "Here are 3 primary colors: red, blue,",
        "Here are the first 4 letters of the alphabet: A, B, C,",
        "Here are 5 vowels: A, E, I, O,",
        "Here are the first 5 odd numbers: 1, 3, 5, 7,",
        "Here are 3 branches of US government: executive, legislative,",
        "Here are the first 4 counting numbers: one, two, three,",
        "Here are 4 suits in a deck of cards: hearts, diamonds, clubs,",
        "Here are 7 colors of the rainbow: red, orange, yellow, green, blue, indigo,",
        "Here are 3 meals of the day: breakfast, lunch,",
        "Here are the first 3 planets from the sun: Mercury, Venus,",
        "Here are 4 basic arithmetic operations: addition, subtraction, multiplication,",
        "Here are 3 types of rocks: igneous, sedimentary,",
        "Here are the first 5 square numbers: 1, 4, 9, 16,",
        "Here are 4 main directions on a compass: north, east, south,",

        # Open-ended lists (arbitrary categories, many possibilities) - 25 prompts
        "Here are the names of 12 countries: Brazil,",
        "Here are the names of 15 cities: London,",
        "Here are the names of 11 trees: oak,",
        "Here are the names of 13 flowers: rose,",
        "Here are the names of 14 fish: salmon,",
        "Here are the names of 10 companies: Apple,",
        "Here are the names of 12 languages: English,",
        "Here are the names of 15 professions: doctor,",
        "Here are the names of 11 sports: soccer,",
        "Here are the names of 14 drinks: water,",
        "Here are the names of 10 emotions: happiness,",
        "Here are the names of 12 tools: hammer,",
        "Here are the names of 15 gemstones: diamond,",
        "Here are the names of 11 weather phenomena: rain,",
        "Here are the names of 14 body parts: arm,",
        "Here are the names of 10 currencies: dollar,",
        "Here are the names of 12 dances: waltz,",
        "Here are the names of 15 furniture items: chair,",
        "Here are the names of 11 fabrics: cotton,",
        "Here are the names of 13 spices: pepper,",
        "Here are the names of 14 landforms: mountain,",
        "Here are the names of 12 religions: Christianity,",
        "Here are the names of 11 natural disasters: earthquake,",
        "Here are the names of 13 art movements: Renaissance,",
        "Here are the names of 12 programming languages: Python,",
    ]
    
    print(f"Created dataset: {len(confident_prompts)} confident, {len(uncertain_prompts)} uncertain, {len(control_prompts_1)} control prompts set 1, {len(control_prompts_2)} control prompts set 2")
    
    return confident_prompts, uncertain_prompts, control_prompts_1, control_prompts_2


# === STEP 2: Finding the Uncertainty Direction ===

def load_model_and_cache_activations(
    confident_prompts: List[str], 
    uncertain_prompts: List[str]
) -> Tuple[HookedTransformer, ActivationCache, ActivationCache]:
    """
    Load gpt2-small and cache activations for all prompts.
    Returns (model, confident_cache, uncertain_cache).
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
    
    return model, confident_cache, uncertain_cache, confident_lengths, uncertain_lengths


def calculate_uncertainty_vector(
    confident_cache: ActivationCache, 
    uncertain_cache: ActivationCache,
    confident_lengths: List[int],
    uncertain_lengths: List[int]
) -> Tensor:
    """
    Calculate the uncertainty direction as the difference between mean activations.
    Uses the final residual stream at the last token position.
    """
    
    # Extract final residual stream activations at actual last token position for each sequence
    # Shape: [batch, seq_len, d_model] -> [batch, d_model] (last meaningful token only)
    confident_resid = confident_cache["resid_post", -1]  # [batch, seq_len, d_model]
    uncertain_resid = uncertain_cache["resid_post", -1]   # [batch, seq_len, d_model]
    
    # Get activations at actual last token positions (before padding)
    confident_activations = t.stack([
        confident_resid[i, confident_lengths[i] - 1, :] for i in range(len(confident_lengths))
    ])
    
    uncertain_activations = t.stack([
        uncertain_resid[i, uncertain_lengths[i] - 1, :] for i in range(len(uncertain_lengths))
    ])
    
    # Calculate mean activations for each condition
    v_confident = confident_activations.mean(dim=0)  # [d_model]
    v_uncertain = uncertain_activations.mean(dim=0)  # [d_model]
    
    # Uncertainty direction
    v_uncertainty = v_uncertain - v_confident  # [d_model]
    
    print(f"Uncertainty vector shape: {v_uncertainty.shape}")
    print(f"Uncertainty vector norm: {v_uncertainty.norm():.3f}")
    
    return v_uncertainty


def sanity_check_projection(
    model: HookedTransformer,
    confident_prompts: List[str],
    uncertain_prompts: List[str], 
    v_uncertainty: Tensor,
    confident_cache: ActivationCache,
    uncertain_cache: ActivationCache,
    confident_lengths: List[int],
    uncertain_lengths: List[int]
) -> None:
    """
    Project all prompts onto uncertainty vector and visualize results.
    """
    
    # Extract activations at actual last token positions
    confident_resid = confident_cache["resid_post", -1]
    uncertain_resid = uncertain_cache["resid_post", -1]
    
    confident_activations = t.stack([
        confident_resid[i, confident_lengths[i] - 1, :] for i in range(len(confident_lengths))
    ])
    
    uncertain_activations = t.stack([
        uncertain_resid[i, uncertain_lengths[i] - 1, :] for i in range(len(uncertain_lengths))
    ])
    
    # Project onto uncertainty direction
    confident_projections = t.einsum('bd,d->b', confident_activations, v_uncertainty)
    uncertain_projections = t.einsum('bd,d->b', uncertain_activations, v_uncertainty)
    
    # Create visualization
    plt.figure(figsize=(10, 6))
    
    # Plot projections
    plt.scatter(range(len(confident_projections)), confident_projections.cpu(), 
               alpha=0.7, label='Confident prompts', color='blue')
    plt.scatter(range(len(uncertain_projections)), uncertain_projections.cpu(), 
               alpha=0.7, label='Uncertain prompts', color='red')
    
    plt.xlabel('Prompt index')
    plt.ylabel('Projection onto uncertainty vector')
    plt.title('Sanity Check: Projection of Activations onto Uncertainty Direction')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Add statistics
    conf_mean = confident_projections.mean().item()
    unc_mean = uncertain_projections.mean().item()
    plt.axhline(conf_mean, color='blue', linestyle='--', alpha=0.5, label=f'Confident mean: {conf_mean:.3f}')
    plt.axhline(unc_mean, color='red', linestyle='--', alpha=0.5, label=f'Uncertain mean: {unc_mean:.3f}')
    
    plt.legend()
    plt.tight_layout()
    plt.savefig('/mnt/c/Users/abhis/OneDrive/Desktop/ARENA_3.0/MATS_Project/sanity_check_projections.png', dpi=300)
    plt.show()
    
    print(f"Confident prompts mean projection: {conf_mean:.3f}")
    print(f"Uncertain prompts mean projection: {unc_mean:.3f}")
    print(f"Difference (should be positive): {unc_mean - conf_mean:.3f}")


# === STEP 3: Causal Intervention ===

def uncertainty_intervention_hook(
    resid_post: Tensor,
    hook,
    v_uncertainty: Tensor,
    alpha: float
) -> Tensor:
    """
    Hook function to add uncertainty vector to residual stream.
    """
    # Add uncertainty vector to the last token position
    resid_post[:, -1, :] += alpha * v_uncertainty
    return resid_post


def test_causal_intervention(
    model: HookedTransformer,
    test_prompt: str,
    v_uncertainty: Tensor,
    alpha_range: np.ndarray
) -> Tuple[List[float], List[float]]:
    """
    Test causal intervention by adding uncertainty vector with different scaling factors.

    This version tracks the probability of the ORIGINAL top token (from unintervened logits)
    as alpha varies. This shows how the intervention affects the model's confidence in its
    original prediction.

    Args:
        model: The transformer model
        test_prompt: The prompt to test intervention on
        v_uncertainty: The uncertainty direction vector
        alpha_range: Range of scaling factors for the intervention

    Returns:
        (entropies, top_token_probs) where top_token_probs tracks the probability
        of the original top token across different alpha values
    """

    entropies = []
    top_token_probs = []

    # Get original prediction for reference (unintervened)
    original_tokens = model.to_tokens(test_prompt)
    original_logits = model(original_tokens)
    original_probs = F.softmax(original_logits[0, -1], dim=-1)
    original_top_token = original_probs.argmax()  # Token that was top WITHOUT intervention

    print(f"Test prompt: '{test_prompt}'")
    print(f"Original top prediction: '{model.to_string(original_top_token)}' (prob: {original_probs.max():.3f})")

    for alpha in tqdm(alpha_range, desc="Testing intervention"):
        # Create hook with current alpha
        hook_fn = functools.partial(
            uncertainty_intervention_hook,
            v_uncertainty=v_uncertainty,
            alpha=alpha
        )

        # Run model with intervention
        logits = model.run_with_hooks(
            original_tokens,
            fwd_hooks=[("blocks.11.hook_resid_post", hook_fn)]  # Last layer
        )

        # Calculate metrics on intervened logits
        probs = F.softmax(logits[0, -1], dim=-1)
        entropy = -(probs * probs.log()).sum().item()  # Entropy of intervened distribution
        top_token_prob = probs[original_top_token].item()  # Probability of ORIGINAL top token in intervened distribution

        entropies.append(entropy)
        top_token_probs.append(top_token_prob)

    return entropies, top_token_probs


def test_causal_intervention_argmax_tracking(
    model: HookedTransformer,
    test_prompt: str,
    v_uncertainty: Tensor,
    alpha_range: np.ndarray
) -> Tuple[List[float], List[float]]:
    """
    Test causal intervention by adding uncertainty vector with different scaling factors.

    This version tracks the probability of the CURRENT argmax token (from intervened logits)
    as alpha varies. This shows how confident the model is in its top prediction at each
    intervention strength.

    Args:
        model: The transformer model
        test_prompt: The prompt to test intervention on
        v_uncertainty: The uncertainty direction vector
        alpha_range: Range of scaling factors for the intervention

    Returns:
        (entropies, top_token_probs) where top_token_probs tracks the probability
        of the argmax token at each alpha value (the current top prediction)
    """

    entropies = []
    top_token_probs = []

    # Get original prediction for reference (unintervened)
    original_tokens = model.to_tokens(test_prompt)
    original_logits = model(original_tokens)
    original_probs = F.softmax(original_logits[0, -1], dim=-1)
    original_top_token = original_probs.argmax()

    print(f"Test prompt: '{test_prompt}'")
    print(f"Original top prediction: '{model.to_string(original_top_token)}' (prob: {original_probs.max():.3f})")

    for alpha in tqdm(alpha_range, desc="Testing intervention"):
        # Create hook with current alpha
        hook_fn = functools.partial(
            uncertainty_intervention_hook,
            v_uncertainty=v_uncertainty,
            alpha=alpha
        )

        # Run model with intervention
        logits = model.run_with_hooks(
            original_tokens,
            fwd_hooks=[("blocks.11.hook_resid_post", hook_fn)]  # Last layer
        )

        # Calculate metrics on intervened logits
        probs = F.softmax(logits[0, -1], dim=-1)
        entropy = -(probs * probs.log()).sum().item()  # Entropy of intervened distribution
        current_top_token = probs.argmax()  # Get argmax token for THIS alpha
        top_token_prob = probs[current_top_token].item()  # Probability of CURRENT top token (argmax at this alpha)

        entropies.append(entropy)
        top_token_probs.append(top_token_prob)

    return entropies, top_token_probs


def plot_intervention_results(
    alpha_range: np.ndarray,
    entropies: List[float], 
    top_token_probs: List[float],
    test_prompt: str,
    prompt_name: str
) -> None:
    """
    Create the key plots showing causal intervention results.
    """
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    
    # Plot 1: Alpha vs Entropy
    ax1.plot(alpha_range, entropies, 'b-o', linewidth=2, markersize=4)
    ax1.set_xlabel('Alpha (intervention strength)')
    ax1.set_ylabel('Output Entropy')
    ax1.set_title('Causal Intervention: Alpha vs Entropy')
    ax1.grid(True, alpha=0.3)
    ax1.axhline(entropies[len(alpha_range)//2], color='red', linestyle='--', alpha=0.5, label='Baseline (α=0)')
    ax1.legend()
    
    # Plot 2: Alpha vs Top Token Probability  
    ax2.plot(alpha_range, top_token_probs, 'r-o', linewidth=2, markersize=4)
    ax2.set_xlabel('Alpha (intervention strength)')
    ax2.set_ylabel('Original Top Token Probability')
    ax2.set_title('Causal Intervention: Alpha vs Top Token Prob')
    ax2.grid(True, alpha=0.3)
    ax2.axhline(top_token_probs[len(alpha_range)//2], color='blue', linestyle='--', alpha=0.5, label='Baseline (α=0)')
    ax2.legend()
    
    plt.suptitle(f'Uncertainty Direction Intervention\nTest Prompt: "{test_prompt}"', fontsize=14)
    plt.tight_layout()
    plt.savefig(f'/mnt/c/Users/abhis/OneDrive/Desktop/ARENA_3.0/MATS_Project/intervention_results_{prompt_name}.png', dpi=300)
    plt.show()


def compare_factual_vs_control_directions(
    model, 
    factual_conf, factual_unc, control_conf, control_unc,
    factual_conf_cache, factual_unc_cache, control_conf_cache, control_unc_cache,
    factual_conf_lengths, factual_unc_lengths, control_conf_lengths, control_unc_lengths,
    v_factual_uncertainty, v_control_2ty
):
    """
    Compare how different prompt types project onto both uncertainty directions.
    This tests whether the 'uncertainty direction' is specific to factual uncertainty 
    or just general confidence patterns.
    """
    
    # Extract activations for all prompt types
    def extract_activations(cache, lengths):
        resid = cache["resid_post", -1]
        return t.stack([resid[i, lengths[i] - 1, :] for i in range(len(lengths))])
    
    factual_conf_acts = extract_activations(factual_conf_cache, factual_conf_lengths)
    factual_unc_acts = extract_activations(factual_unc_cache, factual_unc_lengths)
    control_conf_acts = extract_activations(control_conf_cache, control_conf_lengths)
    control_unc_acts = extract_activations(control_unc_cache, control_unc_lengths)

    # Normalize direction vectors to unit vectors for fair comparison
    v_factual_unit = v_factual_uncertainty / v_factual_uncertainty.norm()
    v_control_unit = v_control_2ty / v_control_2ty.norm()

    # Project all onto both directions (using normalized directions)
    factual_conf_on_factual = t.einsum('bd,d->b', factual_conf_acts, v_factual_unit)
    factual_unc_on_factual = t.einsum('bd,d->b', factual_unc_acts, v_factual_unit)
    control_conf_on_factual = t.einsum('bd,d->b', control_conf_acts, v_factual_unit)
    control_unc_on_factual = t.einsum('bd,d->b', control_unc_acts, v_factual_unit)

    factual_conf_on_control = t.einsum('bd,d->b', factual_conf_acts, v_control_unit)
    factual_unc_on_control = t.einsum('bd,d->b', factual_unc_acts, v_control_unit)
    control_conf_on_control = t.einsum('bd,d->b', control_conf_acts, v_control_unit)
    control_unc_on_control = t.einsum('bd,d->b', control_unc_acts, v_control_unit)
    
    # Calculate means
    means_on_factual = [
        factual_conf_on_factual.mean().item(),
        factual_unc_on_factual.mean().item(), 
        control_conf_on_factual.mean().item(),
        control_unc_on_factual.mean().item()
    ]
    
    means_on_control = [
        factual_conf_on_control.mean().item(),
        factual_unc_on_control.mean().item(),
        control_conf_on_control.mean().item(), 
        control_unc_on_control.mean().item()
    ]
    
    # Create comparison visualization
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

    labels = ['Factual\nConfident', 'Factual\nUncertain', 'Control\nConfident', 'Control\nUncertain']
    colors = ['blue', 'red', 'green', 'orange']

    # Calculate common y-axis limits
    all_values = means_on_factual + means_on_control
    y_max = max(all_values) * 1.1

    # Projections onto factual uncertainty direction
    ax1.bar(labels, means_on_factual, color=colors, alpha=0.7)
    ax1.set_title('Projections onto Factual Uncertainty Direction')
    ax1.set_ylabel('Mean Projection Score')
    ax1.set_ylim(0, y_max)
    ax1.grid(True, alpha=0.3)
    ax1.axhline(0, color='black', linestyle='-', alpha=0.5)

    # Projections onto control uncertainty direction
    ax2.bar(labels, means_on_control, color=colors, alpha=0.7)
    ax2.set_title('Projections onto Control Uncertainty Direction')
    ax2.set_ylabel('Mean Projection Score')
    ax2.set_ylim(0, y_max)
    ax2.grid(True, alpha=0.3)
    ax2.axhline(0, color='black', linestyle='-', alpha=0.5)

    plt.tight_layout()
    plt.savefig('/mnt/c/Users/abhis/OneDrive/Desktop/ARENA_3.0/MATS_Project/factual_vs_control_comparison.png', dpi=300)
    plt.show()
    
    # Truth-seeking analysis: Report all findings honestly
    print("\n=== CONTROL ANALYSIS RESULTS ===")
    print(f"Factual direction - Factual confident: {means_on_factual[0]:.1f}")
    print(f"Factual direction - Factual uncertain: {means_on_factual[1]:.1f}")
    print(f"Factual direction - Difference: {means_on_factual[1] - means_on_factual[0]:.1f}")
    print(f"Factual direction - Control confident: {means_on_factual[2]:.1f}")
    print(f"Factual direction - Control uncertain: {means_on_factual[3]:.1f}")  
    print(f"Factual direction - Control difference: {means_on_factual[3] - means_on_factual[2]:.1f}")
    
    print(f"\nControl direction - Factual confident: {means_on_control[0]:.1f}")
    print(f"Control direction - Factual uncertain: {means_on_control[1]:.1f}")
    print(f"Control direction - Factual difference: {means_on_control[1] - means_on_control[0]:.1f}")
    print(f"Control direction - Control confident: {means_on_control[2]:.1f}")
    print(f"Control direction - Control uncertain: {means_on_control[3]:.1f}")
    print(f"Control direction - Control difference: {means_on_control[3] - means_on_control[2]:.1f}")
    
    # Hypothesis evaluation
    factual_diff_on_factual = means_on_factual[1] - means_on_factual[0]
    control_diff_on_factual = means_on_factual[3] - means_on_factual[2]
    factual_diff_on_control = means_on_control[1] - means_on_control[0]
    control_diff_on_control = means_on_control[3] - means_on_control[2]
    
    print("\n=== HYPOTHESIS EVALUATION ===")
    print("If 'uncertainty direction' is specific to factual uncertainty:")
    print(f"  - Factual prompts should separate well on factual direction: {factual_diff_on_factual:.1f}")
    print(f"  - Control prompts should separate less on factual direction: {control_diff_on_factual:.1f}")
    print(f"  - Ratio (factual separation / control separation): {factual_diff_on_factual/control_diff_on_factual if control_diff_on_factual != 0 else 'inf'}")
    
    if factual_diff_on_factual > 0 and abs(factual_diff_on_factual) > abs(control_diff_on_factual):
        print("  ✓ SUPPORTS hypothesis - factual direction appears more specific to factual uncertainty")
    elif factual_diff_on_factual > 0 and abs(factual_diff_on_factual) <= abs(control_diff_on_factual):
        print("  ? MIXED - factual direction works but isn't clearly more specific than control")
    else:
        print("  ✗ CONTRADICTS hypothesis - factual direction doesn't clearly separate factual uncertainty")


def main():
    """
    Main execution function implementing the uncertainty direction project.
    """
    
    print("=== UNCERTAINTY DIRECTION PROJECT ===\n")
    
    # Step 1: Create dataset
    print("STEP 1: Creating prompt dataset...")
    confident_prompts, uncertain_prompts, control_1_prompts, control_2_prompts = create_prompt_dataset()
    print()
    
    # Step 2: Load model and find uncertainty direction
    print("STEP 2: Finding uncertainty direction...")
    model, confident_cache, uncertain_cache, confident_lengths, uncertain_lengths = load_model_and_cache_activations(
        confident_prompts, uncertain_prompts
    )
    
    v_uncertainty = calculate_uncertainty_vector(confident_cache, uncertain_cache, confident_lengths, uncertain_lengths)
    
    print("\nCreating sanity check visualization...")
    sanity_check_projection(
        model, confident_prompts, uncertain_prompts, 
        v_uncertainty, confident_cache, uncertain_cache,
        confident_lengths, uncertain_lengths
    )
    print()
    
    # Step 3: Causal intervention
    print("STEP 3: Testing causal intervention...")

    # Define test configurations
    test_configs = [
        {
            "prompt": "Prime Minister Narendra",
            "description": "high confidence",
            "test_fn": test_causal_intervention,
            "tracking_mode": "original top token",
            "filename": "high_confidence_original_top_token"
        },
        {
            "prompt": "Here are the names of 5 car companies: Nissan,",
            "description": "low confidence",
            "test_fn": test_causal_intervention,
            "tracking_mode": "original top token",
            "filename": "low_confidence_original_top_token"
        },
        {
            "prompt": "Prime Minister Narendra",
            "description": "high confidence",
            "test_fn": test_causal_intervention_argmax_tracking,
            "tracking_mode": "tracking top token",
            "filename": "high_confidence_tracking_top_token"
        },
        {
            "prompt": "Here are the names of 5 car companies: Nissan,",
            "description": "low confidence",
            "test_fn": test_causal_intervention_argmax_tracking,
            "tracking_mode": "tracking top token",
            "filename": "low_confidence_tracking_top_token"
        }
    ]

    alpha_range = np.linspace(-2.0, 2.0, 21)  # -2 to +2 in 21 steps

    # Run all test configurations
    for config in test_configs:
        print(f"\n--- Testing: {config['description']} ({config['tracking_mode']}) ---")
        entropies, top_token_probs = config["test_fn"](
            model, config["prompt"], v_uncertainty, alpha_range
        )
        print(f"\nIntervention results ({config['tracking_mode']}):")
        print(f"Entropy change from α=-1 to α=+1: {entropies[15] - entropies[5]:.3f}")
        print(f"Top token prob change from α=-1 to α=+1: {top_token_probs[15] - top_token_probs[5]:.3f}")
        plot_intervention_results(alpha_range, entropies, top_token_probs, config["prompt"], config["filename"])

    
    # Step 4: Control prompt analysis
    print("\nSTEP 4: Control prompt analysis...")
    print("Loading and caching control prompts...")
    
    # Load control prompts using same functions
    _, control_1_cache, control_2_cache, control_conf_lengths, control_unc_lengths = load_model_and_cache_activations(
        control_1_prompts, control_2_prompts
    )
    
    # Calculate control uncertainty vector  
    v_control_2ty = calculate_uncertainty_vector(
        control_1_cache, control_2_cache,
        control_conf_lengths, control_unc_lengths
    )
    
    print(f"Control uncertainty vector norm: {v_control_2ty.norm():.3f}")
    print(f"Factual uncertainty vector norm: {v_uncertainty.norm():.3f}")
    
    # Compare all prompt types on both directions
    compare_factual_vs_control_directions(
        model, 
        confident_prompts, uncertain_prompts, control_1_prompts, control_2_prompts,
        confident_cache, uncertain_cache, control_1_cache, control_2_cache,
        confident_lengths, uncertain_lengths, control_conf_lengths, control_unc_lengths,
        v_uncertainty, v_control_2ty
    )
    
    print("\n=== PROJECT COMPLETE ===")
    print("Files saved:")
    print("- sanity_check_projections.png")
    print("- intervention_results.png")
    print("- factual_vs_control_comparison.png")


if __name__ == "__main__":
    main()