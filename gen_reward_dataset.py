# gen_reward_dataset.py
"""
Generate a reward dataset from a trained nanoGPT model.

Each line in reward_dataset.jsonl looks like:
  {"text": "<sampled text>", "reward": <num_words_starting_with_v>}
"""

import os
import json
import pickle
from contextlib import nullcontext

import torch
import tiktoken

from model import GPTConfig, GPT
from rl_reward import num_starting_with_v

out_dir = "out"
init_from = "resume" 
start = "\n"  # samples start like this in sample.py
num_samples = 2000
max_new_tokens = 100 
temperature = 1.0
top_k = 40
seed = 67

# use my gpu
device = "cuda" if torch.cuda.is_available() else "cpu"
dtype = (
    "bfloat16"
    if (torch.cuda.is_available() and torch.cuda.is_bf16_supported())
    else "float16"
)
compile = False
torch.manual_seed(seed)
if torch.cuda.is_available():
    torch.cuda.manual_seed(seed)
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
device_type = "cuda" if "cuda" in device else "cpu"
ptdtype = {
    "float32": torch.float32,
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
}[dtype]
ctx = nullcontext() if device_type == "cpu" else torch.amp.autocast(
    device_type=device_type, dtype=ptdtype
)


# modified from sample.py
if init_from == "resume":
    ckpt_path = os.path.join(out_dir, "ckpt.pt")
    print(f"Loading checkpoint from {ckpt_path}")
    checkpoint = torch.load(ckpt_path, map_location=device)

    gptconf = GPTConfig(**checkpoint["model_args"])
    model = GPT(gptconf)

    state_dict = checkpoint["model"]
    unwanted_prefix = "_orig_mod."
    for k, v in list(state_dict.items()):
        if k.startswith(unwanted_prefix):
            state_dict[k[len(unwanted_prefix):]] = state_dict.pop(k)
    model.load_state_dict(state_dict)

elif init_from.startswith("gpt2"):
    model = GPT.from_pretrained(init_from, dict(dropout=0.0))
else:
    raise ValueError(f"Unsupported init_from={init_from}")

model.eval()
model.to(device)
if compile:
    print("Compiling model with torch.compile()...")
    model = torch.compile(model)

# encoder/decoder modified from samply.py
load_meta = False
if init_from == "resume" and "config" in checkpoint and "dataset" in checkpoint["config"]:
    meta_path = os.path.join("data", checkpoint["config"]["dataset"], "meta.pkl")
    load_meta = os.path.exists(meta_path)

if load_meta:
    print(f"Loading meta from {meta_path}...")
    with open(meta_path, "rb") as f:
        meta = pickle.load(f)
    stoi, itos = meta["stoi"], meta["itos"]
    encode = lambda s: [stoi[c] for c in s]
    decode = lambda l: "".join([itos[i] for i in l])
else:
    print("No meta.pkl found, assuming GPT-2 encodings...")
    enc = tiktoken.get_encoding("gpt2")
    encode = lambda s: enc.encode(s, allowed_special={"<|endoftext|>"})
    decode = lambda l: enc.decode(l)

# start
if start.startswith("FILE:"):
    with open(start[5:], "r", encoding="utf-8") as f:
        start = f.read()

start_ids = encode(start)
x = torch.tensor(start_ids, dtype=torch.long, device=device)[None, ...]


# -------------------------------
dataset = []

with torch.no_grad():
    with ctx:
        for i in range(num_samples):
            y = model.generate(
                x,
                max_new_tokens,
                temperature=temperature,
                top_k=top_k,
            )
            text = decode(y[0].tolist())
            reward = num_starting_with_v(text)
            dataset.append({"text": text, "reward": reward})

            if (i + 1) % 100 == 0:
                print(f"{i+1}/{num_samples} samples done")

out_path = "reward_dataset.jsonl"
with open(out_path, "w", encoding="utf-8") as f:
    for d in dataset:
        f.write(json.dumps(d, ensure_ascii=False) + "\n")

