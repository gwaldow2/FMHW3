import os
import torch
import numpy as np
import tiktoken
from verifier import RewardVerifier  # <--- NEW IMPORT

class PromptLoader:
    def __init__(self, data_dir='data/shakespeare', split='train', device='cuda'):
        self.data_dir = data_dir
        self.split = split
        self.device = device
        
        # Load the binary data (standard NanoGPT format)
        bin_path = os.path.join(data_dir, f'{split}.bin')
        if not os.path.exists(bin_path):
            # Fallback for raw text if bin doesn't exist (simpler debugging)
            self._load_from_text()
        else:
            self.data = np.memmap(bin_path, dtype=np.uint16, mode='r')
            
        print(f"[PromptLoader] Loaded {split} data with {len(self.data)} tokens.")

    def _load_from_text(self):
        # Fallback: encode standard text file on the fly
        print("Warning: .bin file not found, looking for input.txt...")
        file_path = os.path.join(self.data_dir, 'input.txt')
        with open(file_path, 'r', encoding='utf-8') as f:
            data = f.read()
        enc = tiktoken.get_encoding("gpt2")
        self.data = np.array(enc.encode(data), dtype=np.uint16)

    def get_batch(self, batch_size, prompt_len=16):
        """
        Returns a batch of prompts (seeds) for the GRPO loop.
        Shape: (B, T_prompt)
        """
        # We pick random starting points in the dataset
        ix = torch.randint(len(self.data) - prompt_len, (batch_size,))
        
        # Stack them into a tensor
        x = torch.stack([torch.from_numpy((self.data[i:i+prompt_len]).astype(np.int64)) for i in ix])
        
        if self.device == 'cuda':
            x = x.pin_memory().to(self.device, non_blocking=True)
        else:
            x = x.to(self.device)
            
        return x

    def get_fixed_prompts(self, num_prompts=50, prompt_len=16, seed=42):
        """
        Generates a FIXED set of prompts for consistent evaluation.
        This satisfies the 'Prepare prompts and baseline' requirement.
        """
        rng = np.random.RandomState(seed) # Local seed for reproducibility
        ix = rng.randint(len(self.data) - prompt_len, size=(num_prompts,))
        
        x = torch.stack([torch.from_numpy((self.data[i:i+prompt_len]).astype(np.int64)) for i in ix])
        x = x.to(self.device)
        return x

# -----------------------------------------------------------------------------
# Quick Test Block
# -----------------------------------------------------------------------------
if __name__ == '__main__':
    # Run this file directly to test it: 'python data_prompts.py'
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    enc = tiktoken.get_encoding("gpt2")
    
    loader = PromptLoader(device=device)
    verifier = RewardVerifier() # Init the verifier

    # 1. Test Random Batch
    print("\n--- Random Batch Example ---")
    batch = loader.get_batch(batch_size=2, prompt_len=10)
    for row in batch:
        print(f"Prompt: {enc.decode(row.tolist())}")

    # 2. Test Fixed Prompts
    print("\n--- Fixed Eval Prompts ---")
    fixed = loader.get_fixed_prompts(num_prompts=3, prompt_len=6)
    for row in fixed:
        print(f"Eval: {enc.decode(row.tolist())}")

    # 3. Calculate Mean Score on Raw Data
    print("\n--- Dataset Statistics (Natural Baseline) ---")
    # We sample 1000 chunks of length 32 (similar to what your model outputs)
    # to see how often Shakespeare naturally uses the target words.
    num_samples = 1000
    sample_len = 32 
    
    print(f"Sampling {num_samples} chunks of length {sample_len} from real data...")
    
    # Grab random indices using numpy for speed on CPU side
    ix = np.random.randint(0, len(loader.data) - sample_len, size=(num_samples,))
    
    raw_texts = []
    for i in ix:
        # Extract token IDs
        tokens = loader.data[i : i+sample_len].astype(np.int64)
        # Decode
        text = enc.decode(tokens.tolist())
        raw_texts.append(text)
        
    # Run through verifier
    scores = verifier.get_rewards_batch(raw_texts)
    mean_score = sum(scores) / len(scores)
    
    print(f"Mean Verifier Score on Raw Shakespeare: {mean_score:.4f}")
    print(f"(This is the 'Natural Density' of your target words)")