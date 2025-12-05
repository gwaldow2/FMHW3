import os
import torch
import tiktoken
from model import GPT, GPTConfig

# -----------------------------------------------------------------------------
# Configuration
# -----------------------------------------------------------------------------
base_ckpt_path = 'out/ckpt.pt'        # Path to original Pretrained model
rl_ckpt_path = 'out-rl/ckpt_000500.pt' # Path to your RL checkpoint (UPDATE THIS NAME)
device = 'cuda' if torch.cuda.is_available() else 'cpu'
num_samples = 5
max_new_tokens = 50
start_prompt = "The " # Seed the generation with a common word

# -----------------------------------------------------------------------------
# Helper: Model Loader
# -----------------------------------------------------------------------------
def load_model(ckpt_path, device):
    print(f"Loading model from {ckpt_path}...")
    checkpoint = torch.load(ckpt_path, map_location=device)
    gptconf = GPTConfig(**checkpoint['model_args'])
    model = GPT(gptconf)
    
    state_dict = checkpoint['model']
    
    # --- KEY SANITIZATION ---
    # Fix 1: Remove module compilation prefix usually found in base model
    unwanted_prefix = '_orig_mod.'
    for k,v in list(state_dict.items()):
        if k.startswith(unwanted_prefix):
            state_dict[k[len(unwanted_prefix):]] = state_dict.pop(k)
            
    # Fix 2: Remove RLHF wrapper prefix (e.g., if RLHF class wraps GPT in self.model)
    # The RL checkpoint keys likely start with "model." because of the wrapper
    wrapper_prefix = 'model.' 
    # Check if the keys mostly start with 'model.' but the target model doesn't expect it
    if all(k.startswith(wrapper_prefix) for k in list(state_dict.keys()) if 'transformer' in k):
        print("  -> Detected RLHF wrapper keys, stripping 'model.' prefix...")
        for k,v in list(state_dict.items()):
            if k.startswith(wrapper_prefix):
                state_dict[k[len(wrapper_prefix):]] = state_dict.pop(k)

    # Load and prep
    msg = model.load_state_dict(state_dict, strict=False)
    print(f"  -> Loaded with msg: {msg}")
    model.eval()
    model.to(device)
    return model

# -----------------------------------------------------------------------------
# Main Execution
# -----------------------------------------------------------------------------
enc = tiktoken.get_encoding("gpt2")
encode = lambda s: enc.encode(s, allowed_special={"<|endoftext|>"})
decode = lambda l: enc.decode(l)

# Load both models
model_base = load_model(base_ckpt_path, device)
model_rl = load_model(rl_ckpt_path, device)

# Encode prompt
start_ids = encode(start_prompt)
x = (torch.tensor(start_ids, dtype=torch.long, device=device)[None, ...])

print(f"\n{'='*80}")
print(f"PROMPT: '{start_prompt}'")
print(f"{'='*80}\n")

with torch.no_grad():
    for k in range(num_samples):
        # Generate Baseline
        y_base = model_base.generate(x, max_new_tokens, temperature=0.8, top_k=200)
        text_base = decode(y_base[0].tolist())
        
        # Generate RL
        y_rl = model_rl.generate(x, max_new_tokens, temperature=0.8, top_k=200)
        text_rl = decode(y_rl[0].tolist())
        
        print(f"Sample {k+1}:")
        print(f"--- BASE ---")
        print(text_base)
        print(f"--- RL   ---")
        print(text_rl)
        print("-" * 40)