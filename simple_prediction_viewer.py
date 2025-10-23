#!/usr/bin/env python3
"""
Simple script to view model predictions and probabilities for any prompt.
Based on the uncertainty_direction.py approach but simplified for interactive use.
"""

import torch as t
import torch.nn.functional as F
from transformer_lens import HookedTransformer

device = t.device("cuda" if t.cuda.is_available() else "cpu")
t.set_grad_enabled(False)

def load_model():
    """Load GPT-2 small model."""
    print("Loading gpt2-small...")
    model = HookedTransformer.from_pretrained("gpt2-small")
    model.to(device)
    return model

def get_next_token_predictions(model, prompt, top_k=20):
    """
    Get the top-k most likely next tokens and their probabilities.
    
    Args:
        model: HookedTransformer model
        prompt: Input text string
        top_k: Number of top predictions to return
    
    Returns:
        List of (token_string, probability) tuples
    """
    # Tokenize the prompt
    tokens = model.to_tokens(prompt)
    
    # Get logits from the model
    logits = model(tokens)
    
    # Get logits for the last token position (next token prediction)
    next_token_logits = logits[0, -1, :]
    
    # Convert to probabilities
    probs = F.softmax(next_token_logits, dim=-1)
    
    # Get top-k predictions
    top_probs, top_indices = t.topk(probs, top_k)
    
    # Convert token indices to strings
    predictions = []
    for i in range(top_k):
        token_id = top_indices[i].item()
        token_str = model.to_string(token_id)
        prob = top_probs[i].item()
        predictions.append((token_str, prob))
    
    return predictions

def calculate_entropy(model, prompt):
    """Calculate the entropy of the next token distribution."""
    tokens = model.to_tokens(prompt)
    logits = model(tokens)
    next_token_logits = logits[0, -1, :]
    probs = F.softmax(next_token_logits, dim=-1)
    
    # Calculate entropy: -sum(p * log(p))
    entropy = -(probs * probs.log()).sum().item()
    return entropy

def main():
    """Interactive script to test model predictions."""
    model = load_model()
    
    print("\n=== Simple Model Prediction Viewer ===")
    print("Enter prompts to see the model's next token predictions.")
    print("Type 'quit' to exit.\n")
    
    while True:
        # Get user input
        prompt = input("Enter prompt: ").strip()
        
        if prompt.lower() in ['quit', 'exit', 'q']:
            break
            
        if not prompt:
            continue
            
        try:
            # Get predictions
            predictions = get_next_token_predictions(model, prompt, top_k=15)
            entropy = calculate_entropy(model, prompt)
            
            print(f"\nPrompt: '{prompt}'")
            print(f"Entropy: {entropy:.3f}")
            print(f"Top 15 next token predictions:")
            print("-" * 50)
            
            for i, (token, prob) in enumerate(predictions, 1):
                # Clean up token display (remove special characters for readability)
                display_token = repr(token)[1:-1]  # Remove outer quotes but keep escape sequences
                print(f"{i:2d}. {display_token:<20} {prob:.4f} ({prob*100:.1f}%)")
            
            print()
            
        except Exception as e:
            print(f"Error processing prompt: {e}")
            print()

if __name__ == "__main__":
    main()