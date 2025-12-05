import os
import re
import torch
import tiktoken
from model import GPTConfig, GPT, RLHF

device = "cuda" if torch.cuda.is_available() else "cpu"

# ---- paths: update if needed ----
BASE_CKPT = "out/ckpt.pt"       # pretrained LM
RL_CKPT   = "out-rl/ckpt.pt"    # RL-trained checkpoint
# ---------------------------------

enc = tiktoken.get_encoding("gpt2")

# --- Helper: Safe Decode ---
def safe_decode(ids):
    # Filter out any tokens that are not in standard GPT-2 vocab (50257+)
    valid_ids = [t for t in ids if t < 50257]
    return enc.decode(valid_ids)

def has_v_word(text: str) -> int:
    words = re.findall(r"[A-Za-z]+", text)
    return int(any(w.lower().startswith("v") for w in words))

def load_gpt_from_ckpt(path):
    print(f"Loading Base Model from {path}...")
    ckpt = torch.load(path, map_location=device)
    
    # Handle Dict vs Object config
    if "model_args" in ckpt:
        gptconf = GPTConfig(**ckpt["model_args"])
    else:
        raw_config = ckpt.get("config", {})
        if isinstance(raw_config, dict):
            # Filter keys to prevent "unexpected keyword argument" errors
            valid_keys = {'n_layer', 'n_head', 'n_embd', 'block_size', 'vocab_size', 'dropout', 'bias'}
            clean_config = {k: v for k, v in raw_config.items() if k in valid_keys}
            gptconf = GPTConfig(**clean_config)
        else:
            gptconf = raw_config

    model = GPT(gptconf)
    
    state_dict = ckpt["model"]
    unwanted_prefix = '_orig_mod.'
    for k,v in list(state_dict.items()):
        if k.startswith(unwanted_prefix):
            state_dict[k[len(unwanted_prefix):]] = state_dict.pop(k)

    model.load_state_dict(state_dict, strict=False)
    model.to(device)
    model.eval()
    return model

def load_rl_from_ckpt(path):
    print(f"Loading RL Model from {path}...")
    ckpt = torch.load(path, map_location=device)
    
    # --- FIX: Robust Config Loading (Sanitization) ---
    if "config" in ckpt:
        raw_conf = ckpt["config"]
        if isinstance(raw_conf, dict):
            # Create a clean dictionary with ONLY valid keys
            valid_keys = {'n_layer', 'n_head', 'n_embd', 'block_size', 'vocab_size', 'dropout', 'bias'}
            clean_conf = {k: v for k, v in raw_conf.items() if k in valid_keys}
            gptconf = GPTConfig(**clean_conf)
        else:
            gptconf = raw_conf
    else:
        # Fallback to model_args if config isn't there
        gptconf = GPTConfig(**ckpt["model_args"])
        
    base = GPT(gptconf)
    
    # RLHF wrapper 
    rl = RLHF(base, mode="RL", discrete_reward=True)
    
    state_dict = ckpt["model"]
    unwanted_prefix = '_orig_mod.'
    for k,v in list(state_dict.items()):
        if k.startswith(unwanted_prefix):
            state_dict[k[len(unwanted_prefix):]] = state_dict.pop(k)

    rl.load_state_dict(state_dict, strict=False)
    rl.to(device)
    rl.eval()
    return rl

@torch.no_grad()
def sample_model(model, kind, n_samples=100, prompt="\nOnce upon a time", max_new_tokens=32):
    print(f"\n=== Sampling {n_samples} outputs from {kind} ===")
    ids = torch.tensor(enc.encode(prompt), dtype=torch.long, device=device)[None, :]
    total_v = 0
    for i in range(n_samples):
        # Handle RLHF wrapper vs Standard GPT
        if isinstance(model, RLHF):
            # [0][0] extracts the sequence from the batch tuple
            out = model.generate(ids, max_new_tokens, device, max_new_tokens)[0][0]
        else:
            out = model.generate(idx=ids, max_new_tokens=max_new_tokens)[0]
        
        text = safe_decode(out.tolist())
        
        v_reward = has_v_word(text)
        total_v += v_reward
        if i < 5:  # print a few examples
            print(f"\n[{kind} sample {i}] reward={v_reward}")
            print(text)
    print(f"\n{kind}: fraction with V-word = {total_v / n_samples:.3f}")

def main():
    base = load_gpt_from_ckpt(BASE_CKPT)
    rl   = load_rl_from_ckpt(RL_CKPT) 

    sample_model(base, "base LM")
    sample_model(rl,   "RL-trained LM")

if __name__ == "__main__":
    main()