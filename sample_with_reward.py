# sample_with_reward.py
"""
Generate samples from the base LM and score them with the trained reward model.

Assumes:
  - Base LM checkpoint:      out/ckpt.pt
  - Reward model checkpoint: out_reward/ckpt.pt
  - Data was prepared using enc.encode_ordinary with enc = tiktoken.get_encoding("gpt2")
"""

import os
from contextlib import nullcontext

import torch
import tiktoken

from model import GPTConfig, GPT, RLHF

# ------------ CONFIG ------------
base_ckpt_path   = os.path.join("out", "ckpt.pt")
reward_ckpt_path = os.path.join("out_reward", "ckpt.pt")

prompt          = "\nOnce upon a time"
num_samples     = 8
max_new_tokens  = 50
temperature     = 1.0
top_k           = 40
# -------------------------------


# ---- device / dtype ----
device = "cuda" if torch.cuda.is_available() else "cpu"
dtype = "float16"
ptdtype = {
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
    "float32": torch.float32,
}[dtype]
device_type = "cuda" if "cuda" in device else "cpu"
ctx = nullcontext() if device_type == "cpu" else torch.amp.autocast(
    device_type=device_type, dtype=ptdtype
)


# ---- tiktoken encoder/decoder (matches data prep) ----
enc = tiktoken.get_encoding("gpt2")
EOT = enc.eot_token  # usually 50256

def encode(s: str):
    # use same as prepare_shakespeare_char.py: encode_ordinary (no special tokens)
    return enc.encode_ordinary(s)

def decode(idx_list):
    # IMPORTANT: clamp any out-of-vocab ids into a valid token (e.g., EOT)
    safe_ids = [i if i < enc.n_vocab else EOT for i in idx_list]
    return enc.decode(safe_ids)


# ---- load base LM ----
print(f"Loading base LM from {base_ckpt_path}")
base_ckpt = torch.load(base_ckpt_path, map_location=device)

gptconf = GPTConfig(**base_ckpt["model_args"])
lm = GPT(gptconf)
state_dict = base_ckpt["model"]
unwanted_prefix = "_orig_mod."
for k, v in list(state_dict.items()):
    if k.startswith(unwanted_prefix):
        state_dict[k[len(unwanted_prefix):]] = state_dict.pop(k)
lm.load_state_dict(state_dict)
lm.to(device)
lm.eval()
print(f"number of parameters (LM): {sum(p.numel() for p in lm.parameters())/1e6:.2f}M")


# ---- load reward model (RLHF with 2-dim discrete head) ----
print(f"Loading reward model from {reward_ckpt_path}")
reward_ckpt = torch.load(reward_ckpt_path, map_location=device)

reward_gptconf = GPTConfig(**reward_ckpt["model_args"])
reward_backbone = GPT(reward_gptconf)

# >>> THIS IS THE CRUCIAL PART: discrete_reward=True to get a 2-dim head <<<
reward_model = RLHF(reward_backbone, mode="reward", discrete_reward=True)

reward_state = reward_ckpt["model"]
for k, v in list(reward_state.items()):
    if k.startswith(unwanted_prefix):
        reward_state[k[len(unwanted_prefix):]] = reward_state.pop(k)
reward_model.load_state_dict(reward_state)
reward_model.to(device)
reward_model.eval()
print(f"number of parameters (reward model): {sum(p.numel() for p in reward_model.parameters())/1e6:.2f}M")


@torch.no_grad()
def reward_score(text: str) -> float:
    """
    Score text with the learned DISCRETE reward model.
    The checkpoint's reward_head has shape [2, 32], so we interpret
    output as [p(no_reward), p(reward)] and return the reward prob.
    """
    ids = encode(text)
    if len(ids) == 0:
        return 0.0
    block_size = reward_gptconf.block_size
    ids = ids[:block_size]
    x = torch.tensor(ids, dtype=torch.long, device=device)[None, :]

    with ctx:
        out = reward_model(x)

    # In discrete mode RLHF used in ProbRewardModelTrainer returns:
    #   reward_probs, logits   (based on your trainer code)
    if isinstance(out, tuple) and len(out) >= 1:
        reward_probs = out[0]
    else:
        reward_probs = out

    # Expect shape (B, T, 2); take last token, positive class (index 1)
    if reward_probs.ndim == 3 and reward_probs.size(-1) == 2:
        return float(reward_probs[0, -1, 1].item())
    elif reward_probs.ndim == 2 and reward_probs.size(-1) == 2:
        # (B,2) case
        return float(reward_probs[0, 1].item())
    else:
        # Fallback: just take last scalar
        return float(reward_probs.view(-1)[-1].item())


@torch.no_grad()
def generate_candidates(
    prompt: str,
    num_samples: int,
    max_new_tokens: int,
    temperature: float,
    top_k: int,
):
    """Generate num_samples completions from the base LM."""
    start_ids = encode(prompt)
    if len(start_ids) == 0:
        raise ValueError("Prompt produced no tokens under GPT-2 encoding.")
    block_size = gptconf.block_size
    start_ids = start_ids[-block_size:]  # keep last block_size tokens
    x = torch.tensor(start_ids, dtype=torch.long, device=device)[None, :]

    candidates = []
    with ctx:
        for _ in range(num_samples):
            y = lm.generate(
                x,
                max_new_tokens,
                temperature=temperature,
                top_k=top_k,
            )
            text = decode(y[0].tolist())
            candidates.append(text)
    return candidates


if __name__ == "__main__":
    print(f"Prompt: {repr(prompt)}")

    cands = generate_candidates(
        prompt,
        num_samples=num_samples,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_k=top_k,
    )

    scored = [(reward_score(t), t) for t in cands]
    scored.sort(key=lambda x: x[0], reverse=True)

    print("High Reward")
    print("Reward:", scored[0][0])
    print(scored[0][1])

    print("\nLow Reward")
    print("Reward:", scored[-1][0])
    print(scored[-1][1])
