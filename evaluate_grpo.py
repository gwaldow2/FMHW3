import torch
import tiktoken
import sys
import gc
from model import GPT, GPTConfig
from data_prompts import PromptLoader
from verifier import RewardVerifier

# -----------------------------------------------------------------------------
# Configuration
# -----------------------------------------------------------------------------
device = 'cuda' if torch.cuda.is_available() else 'cpu'

# Paths
base_ckpt_path = 'out/ckpt.pt'          # The original homework model
grpo_ckpt_path = 'out-grpo/ckpt_980.pt' # Your best GRPO checkpoint (Check filename!)

# Evaluation Settings
num_samples = 50          
max_gen_len = 22

# -----------------------------------------------------------------------------
# Helper: Safe Decoder (Prevents crashes on ghost tokens)
# -----------------------------------------------------------------------------
enc = tiktoken.get_encoding("gpt2")

def safe_decode(ids):
    # Filter out any tokens that are not in standard GPT-2 vocab (50257+)
    valid_ids = [t for t in ids if t < 50257]
    return enc.decode(valid_ids)

# -----------------------------------------------------------------------------
# Helper: Model Evaluator Function
# -----------------------------------------------------------------------------
def evaluate_model(name, ckpt_path, prompts):
    print(f"\n{'='*40}")
    print(f"Evaluating Model: {name}")
    print(f"Loading from {ckpt_path}...")
    
    try:
        checkpoint = torch.load(ckpt_path, map_location=device)
    except FileNotFoundError:
        print(f"Error: Could not find {ckpt_path}.")
        return None

    # --- Handle different config keys ---
    if 'model_args' in checkpoint:
        gptconf = GPTConfig(**checkpoint['model_args'])
    elif 'config' in checkpoint:
        gptconf = checkpoint['config']
    else:
        print(f"Error: Could not find configuration in {name}.")
        return None

    model = GPT(gptconf)
    
    # --- Load State Dict ---
    state_dict = checkpoint['model']
    unwanted_prefix = '_orig_mod.'
    for k,v in list(state_dict.items()):
        if k.startswith(unwanted_prefix):
            state_dict[k[len(unwanted_prefix):]] = state_dict.pop(k)
            
    model.load_state_dict(state_dict, strict=False)
    model.to(device)
    model.eval()

    # --- Generate ---
    print(f"Generating {len(prompts)} samples...")
    with torch.no_grad():
        seq_full = model.generate(prompts, max_new_tokens=max_gen_len)

    # Decode only the completion part
    prompt_len = prompts.size(1)
    completions = seq_full[:, prompt_len:]
    
    texts = [safe_decode(row.tolist()) for row in completions]

    # --- Score ---
    verifier = RewardVerifier()
    scores = verifier.get_rewards_batch(texts)
    mean_score = sum(scores) / len(scores)

    print(f"Mean Reward: {mean_score:.4f}")
    print("-" * 20)
    print("Representative Examples:")
    for i in range(min(3, len(texts))):
        print(f"Prompt: {safe_decode(prompts[i].tolist())}")
        print(f"Output: {texts[i]}")
        print(f"Score:  {scores[i]}")
        print("-" * 20)
        
    # Cleanup memory
    del model
    torch.cuda.empty_cache()
    gc.collect()
    
    return mean_score

# -----------------------------------------------------------------------------
# Main Execution
# -----------------------------------------------------------------------------
def main():
    # 1. Setup Data (Fixed prompts for fair comparison)
    loader = PromptLoader(split='val', device=device)
    print(f"Preparing {num_samples} fixed prompts...")
    prompts = loader.get_fixed_prompts(num_prompts=num_samples)

    # 2. Evaluate Base Model
    base_score = evaluate_model("Baseline (Pretrained)", base_ckpt_path, prompts)

    # 3. Evaluate GRPO Model
    grpo_score = evaluate_model("GRPO (RL-Trained)", grpo_ckpt_path, prompts)

    # 4. Final Comparison
    if base_score is not None and grpo_score is not None:
        print(f"\n{'='*40}")
        print("FINAL COMPARISON")
        print(f"{'='*40}")
        print(f"Baseline Score: {base_score:.4f}")
        print(f"GRPO Score:     {grpo_score:.4f}")
        print(f"Improvement:    {grpo_score - base_score:+.4f}")
        print(f"{'='*40}")

if __name__ == '__main__':
    main()