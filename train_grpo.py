import os
import time
import math
import torch
import torch.nn.functional as F
import wandb
from model import GPT, GPTConfig
from data_prompts import PromptLoader
from verifier import RewardVerifier

# -----------------------------------------------------------------------------
# GRPO Configuration
# -----------------------------------------------------------------------------
# I/O
out_dir = 'out-grpo'
save_interval = 20
eval_interval = 20
log_interval = 1

# Data
# NOTE: prompt_len + max_gen_len MUST be <= block_size (32)
batch_size = 4
group_size = 4
prompt_len = 10         
max_gen_len = 22        

# Model
init_from = 'out/ckpt.pt' 
device = 'cuda' if torch.cuda.is_available() else 'cpu'

# Optimization
learning_rate = 1e-5
max_iters = 1000
beta = 0.04
clip_eps = 0.2

# WandB
use_wandb = True
wandb_project = "nanoGPT-GRPO"
wandb_run_name = "grpo-thee-thou"

# -----------------------------------------------------------------------------
# Helper: Load Model
# -----------------------------------------------------------------------------
def load_gpt_model(ckpt_path, device):
    print(f"Loading model from {ckpt_path}...")
    checkpoint = torch.load(ckpt_path, map_location=device)
    gptconf = GPTConfig(**checkpoint['model_args'])
    model = GPT(gptconf)
    
    state_dict = checkpoint['model']
    unwanted_prefix = '_orig_mod.'
    for k,v in list(state_dict.items()):
        if k.startswith(unwanted_prefix):
            state_dict[k[len(unwanted_prefix):]] = state_dict.pop(k)
            
    model.load_state_dict(state_dict, strict=False)
    model.to(device)
    return model

# -----------------------------------------------------------------------------
# Main Training Loop
# -----------------------------------------------------------------------------
def main():
    os.makedirs(out_dir, exist_ok=True)
    torch.manual_seed(1337)

    if use_wandb:
        wandb.init(project=wandb_project, name=wandb_run_name, config={
            "learning_rate": learning_rate, 
            "max_iters": max_iters,
            "beta": beta
        })

    # 1. Init Components
    model = load_gpt_model(init_from, device)
    model.train()
    
    print("Creating reference model...")
    ref_model = load_gpt_model(init_from, device)
    ref_model.eval()
    ref_model.requires_grad_(False)

    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    loader = PromptLoader(split='train', device=device)
    verifier = RewardVerifier()
    
    # Init encoder once
    import tiktoken
    enc = tiktoken.get_encoding("gpt2")

    print(f"Starting GRPO training on {device}...")
    
    # 2. Training Loop
    for iter_num in range(max_iters):
        t0 = time.time()
        
        # --- STEP 1: ROLLOUT ---
        prompts = loader.get_batch(batch_size, prompt_len=prompt_len)
        prompts_repeated = prompts.repeat_interleave(group_size, dim=0)
        
        with torch.no_grad():
            seq_full = model.generate(prompts_repeated, max_new_tokens=max_gen_len)
            
        completions_tokens = seq_full[:, prompt_len:]
        
        # --- FIX: Safe Decode (Filter out ghost tokens >= 50257) ---
        def safe_decode(ids):
            valid_ids = [t for t in ids if t < 50257]
            return enc.decode(valid_ids)
            
        completions_text = [safe_decode(row.tolist()) for row in completions_tokens]

        # --- STEP 2: SCORING ---
        rewards_list = verifier.get_rewards_batch(completions_text)
        rewards = torch.tensor(rewards_list, device=device, dtype=torch.float32)
        
        # Advantage Calculation
        rewards_grouped = rewards.view(batch_size, group_size)
        mean_grouped = rewards_grouped.mean(dim=1, keepdim=True)
        std_grouped = rewards_grouped.std(dim=1, keepdim=True) + 1e-8
        advantages = (rewards_grouped - mean_grouped) / std_grouped
        advantages = advantages.view(-1)

        # --- STEP 3: LOSS ---
        # Pass targets=seq_full to force model to output full sequence logits
        logits, _ = model(seq_full, targets=seq_full)
        with torch.no_grad():
            ref_logits, _ = ref_model(seq_full, targets=seq_full)

        # Shift: "Logits at step t" predict "Token at step t+1"
        logits = logits[:, :-1, :]
        ref_logits = ref_logits[:, :-1, :]
        targets = seq_full[:, 1:]
        
        # Calculate Log Probs
        log_probs_all = F.log_softmax(logits, dim=-1)
        ref_log_probs_all = F.log_softmax(ref_logits, dim=-1)
        
        # Gather probabilities of the actual chosen tokens
        token_log_probs = torch.gather(log_probs_all, 2, targets.unsqueeze(-1)).squeeze(-1)
        ref_token_log_probs = torch.gather(ref_log_probs_all, 2, targets.unsqueeze(-1)).squeeze(-1)
        
        # Masking (Align with shifted targets)
        mask = torch.zeros_like(targets, dtype=torch.float32)
        mask[:, prompt_len-1:] = 1.0 

        # KL Penalty
        ratio_log = token_log_probs - ref_token_log_probs.detach()
        kl_div = torch.exp(ratio_log) * ratio_log 
        
        # PPO Loss
        old_log_probs = token_log_probs.detach()
        ratio = torch.exp(token_log_probs - old_log_probs)
        adv_expanded = advantages.unsqueeze(1) 
        
        pg_loss_1 = -adv_expanded * ratio
        pg_loss_2 = -adv_expanded * torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps)
        pg_loss = torch.max(pg_loss_1, pg_loss_2)
        
        loss_per_token = pg_loss + beta * kl_div
        loss = (loss_per_token * mask).sum() / mask.sum()

        # --- STEP 4: UPDATE ---
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        # --- LOGGING ---
        dt = time.time() - t0
        
        if iter_num % log_interval == 0:
            mean_reward = rewards.mean().item()
            mean_kl = ((kl_div * mask).sum() / mask.sum()).item()
            print(f"iter {iter_num}: loss {loss.item():.4f}, reward {mean_reward:.4f}, kl {mean_kl:.4f}, time {dt*1000:.2f}ms")
            
            if use_wandb:
                wandb.log({
                    "iter": iter_num,
                    "train/loss": loss.item(),
                    "train/mean_reward": mean_reward,
                    "train/mean_kl": mean_kl,
                })
            
        if iter_num > 0 and iter_num % save_interval == 0:
            checkpoint = {
                'model': model.state_dict(),
                'optimizer': optimizer.state_dict(),
                'iter_num': iter_num,
                'config': model.config,
            }
            torch.save(checkpoint, os.path.join(out_dir, f'ckpt_{iter_num}.pt'))

    print("Training Complete.")
    if use_wandb:
        wandb.finish()

if __name__ == '__main__':
    main()