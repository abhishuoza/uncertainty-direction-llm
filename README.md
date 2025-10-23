# Searching for an Uncertainty Direction in LLM Activation Space

## Project Overview

This project investigated whether **uncertainty** can be represented as a linear direction in large language model (LLM) activation space. The hypothesis was that if we compute the mean activation difference between confident and uncertain prompt sets, we would find a direction that specifically captures uncertainty, which could then be used for causal interventions to modulate model confidence.

**Result: Null hypothesis.** I found that mean difference directions in activation space capture surface-level statistical patterns (categories, sentence structure etc.) rather than an abstract properties like uncertainty.

## Methodology

### Experimental Design

The approach followed three main steps:

1. **Dataset Creation**: Create pairs of prompts that differ in model uncertainty
2. **Direction Extraction**: Compute the "uncertainty direction" as the difference between mean activations
3. **Causal Intervention**: Test whether adding this direction to confident prompts increases their uncertainty

### Model

- **Model**: GPT-2 Small (TransformerLens implementation)
- **Activation extraction**: Final residual stream (`resid_post`) at layer 11
- **Device**: CUDA (GPU)

## Iterations and Findings

I iterated over multiple different sets of prompts along with control prompts to see if we can make out the uncertainty direction. However, this proved to be quite challenging and even after multiple different iterations of prompt sets, I was unable to make out a direction that corresponds to a high level concept such as uncertanty, becuase the vector difference amounted largely to some categorical difference between the prompt sets.

### Iteration 1: Different Categories and Structures

**Design:**
- Confident prompts: `"President Barack"`, `"The capital of France,"` (factual recall, proper nouns)
- Uncertain prompts: `"Here are 5 colors: teal,"`, `"Here are 7 animals: dog,"` (list continuation, common nouns)

**Result:** Unembedding analysis showed the direction pointed toward Animals, colors, vegetables (common nouns from uncertain prompt set)

**Conclusion:** Confounded by different semantic categories.

---

### Iteration 2: Same Structure, Different Categories

**Design:**
- Both confident and uncertain used list continuation format, but different categories: colors/animals/vegetables vs. instruments/fruits/birds

**Control experiment added:**
Control 1 vs Control 2: Different categories but both uncertain, to check if any arbitrary direction can separate confident/uncertain just as well as our prompts.

**Result:** Both the "factual uncertainty direction" and the "control direction" separated confident from uncertain prompts equally well.

**Conclusion:** The direction was still capturing distributional differences between prompt sets, not uncertainty per se.

---

### Iteration 3: Same Categories, Sequential vs. Random Ordering

**Design:**
- **Confident**: Sequential ordering (e.g., `"The days: Monday, Tuesday, Wednesday,"` → "Thursday")
- **Uncertain**: Random ordering (e.g., `"The days: Friday, Monday, Wednesday,"` → ???)
- Same categories (days, months, alphabet, numbers, planets, etc.) and sentence structure, with only difference as ordering

**Result:** Unembedding analysis showed the direction pointed toward Numbers (especially 2, 3, 7, 6, 4, 5, 8) and away from control characters

**Conclusion:** Even with maximally controlled prompts, the linear direction captures surface features (sequential vs. random patterns) rather than the abstract concept of uncertainty.

---

## Insights

### The Fundamental Problem

**I was unable to create prompt pairs where the only difference is uncertainty without introducing confounds.**

Any surface feature varied to change uncertainty gets captured by the linear direction:
- Different categories → semantic differences
- Different structures → syntactic patterns
- Different orderings → sequential/numerical patterns

### Conclusion

Mean difference directions in activation space capture **whatever statistically differentiates two sets of examples**. These differences are invariably surface-level features rather than abstract semantic properties like "uncertainty".

This project demonstrates that linear directions extracted via mean activation differences do not reliably capture abstract semantic properties like uncertainty in LLMs. While the approach works for some interpretability tasks (e.g., finding gender or sentiment directions), it fails when other features inevitably correlate with the target property.

The methodology assumes that averaging out noise and idiosyncrasies will leave only the semantic signal of interest. However, in practice, surface features (syntax, lexical categories, sequential patterns) create strong, consistent statistical signals, and abstract semantic properties may not have simple linear representations.

The systematic exploration of confounds and the use of control experiments provides a template for rigorously evaluating mechanistic interpretability methods. The null result is itself a contribution: it shows that not all semantic properties can be captured as simple linear directions in activation space.


### Control Experiments Are Critical

Our control experiments (comparing factual vs. control directions) were essential for identifying that the methodology itself was flawed. Without controls, we might have concluded the initial results were meaningful.

### Alternative Approaches

To study uncertainty in LLMs, future work could explore:

1. **Single-example interventions**: Study uncertainty on individual examples rather than averaging across datasets
2. **Uncertainty estimation methods**: Use model logits directly (entropy, top-k probability) rather than trying to find activation space directions
4. **Rigorous prompts**: Come up with undeniably identical prompts where the only difference could be the uncertainty and look beyond just the final activations

## Technical Implementation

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

### Unembedding Analysis

To understand what a direction "means," we project it through the unembedding matrix:

```python
logits = v_uncertainty @ model.W_U  # [d_model] @ [d_model, vocab_size] -> [vocab_size]
```

This reveals which tokens the direction points toward/away from in vocabulary space.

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
