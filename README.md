# Searching for an Uncertainty Direction in LLM Activation Space

## Project Overview

This project investigated whether **uncertainty** can be represented as a linear direction in large language model (LLM) activation space. The hypothesis was that if we compute the mean activation difference between confident and uncertain prompt sets, we would find a direction that specifically captures uncertainty, which could then be used for causal interventions to modulate model confidence.

**Result: Null hypothesis.** I found that mean difference directions in activation space capture surface-level statistical patterns (categories, sentence structure etc.) rather than an abstract properties like uncertainty.

More details are in `report.md`.

## Implementation

### Files

- `uncertainty_direction.py`: Main experimental pipeline (Steps 1-4)
- `uncertainty_direction_unembedding.py`: Analyzes what tokens the direction points toward
- `prompt_pairs.py`: Final iteration of carefully controlled prompt pairs
- `simple_prediction_viewer.py`: Tool for inspecting model predictions on individual prompts

### Key Functions

```python
# Extract activations at last token position
def calculate_uncertainty_vector(confident_cache, uncertain_cache, lengths):
    confident_activations = extract_last_token_activations(confident_cache, lengths)
    uncertain_activations = extract_last_token_activations(uncertain_cache, lengths)

    v_confident = confident_activations.mean(dim=0)
    v_uncertain = uncertain_activations.mean(dim=0)

    return v_uncertain - v_confident

# Causal intervention
def uncertainty_intervention_hook(resid_post, hook, v_uncertainty, alpha):
    resid_post[:, -1, :] += alpha * v_uncertainty
    return resid_post
```
## Requirements

```
torch
transformer-lens
numpy
matplotlib
jaxtyping
tqdm
```

## Usage

```bash
# Main experiment
python uncertainty_direction.py

# Analyze what direction points toward
python uncertainty_direction_unembedding.py

# View individual prompt predictions
python simple_prediction_viewer.py
```
