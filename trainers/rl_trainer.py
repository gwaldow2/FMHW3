import torch
import numpy as np
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.distributed import destroy_process_group
import time, os
from model import RLHF
from trainers.trainer import Trainer
import wandb

# TODO: this works but is currently crude and incomplete, critic implementation plus PPO are obvious next steps
class PolicyGradientTrainer(Trainer):
    def __init__(self, config):
        super().__init__(config)
        import tiktoken
        self.enc = tiktoken.get_encoding("gpt2")
        self.mode = 'RL'
    
    def train(self):

        self.setup_ddp()

        ctx, meta_vocab_size = self.setup()

        # model init
        model = self.init_model()

        model = RLHF(model, self.mode, discrete_reward=self.config['discrete_reward'])

        if self.config['init_multihead_from'] == 'scratch':
            print("initializing multihead from scratch")
        else:
            if self.config['init_multihead_from'] == 'resume':
                print(f"Resuming training from {self.config['out_dir_multihead']}")
                # resume training from a checkpoint.
                ckpt_path = os.path.join(self.config['out_dir_multihead'], 'ckpt.pt')
                checkpoint = torch.load(ckpt_path, map_location=self.device)      
                state_dict = checkpoint['model']
                # fix the keys of the state dictionary :(
                # honestly no idea how checkpoints sometimes get this prefix, have to debug more
                unwanted_prefix = '_orig_mod.'
                for k,v in list(state_dict.items()):
                    if k.startswith(unwanted_prefix):
                        state_dict[k[len(unwanted_prefix):]] = state_dict.pop(k)
                model.load_state_dict(state_dict)

        
        if self.config['hard_code_reward']:
            reward_model = None
            print('Using hard-coded reward')
        else:
            print('Using learned reward model')
            if self.config['separate_reward_model']:
                import copy
                reward_model = copy.deepcopy(model)
                print('Reward model instantiated separately')
            else:
                reward_model = model
                print('Reward model and actor model share backbone')
            reward_model.to(self.device)
        
        model.to(self.device)
        
        # actor_optimizer = torch.optim.AdamW(model.model.policy_head.parameters(), lr=1e-2)
        actor_optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

        # wandb
        if self.wandb_log and self.master_process:
            wandb.init(project=self.wandb_project, name=self.wandb_run_name, config=self.config)

        rl_out_dir = "out-rl"
        if self.master_process:
            os.makedirs(rl_out_dir, exist_ok=True)

        last_time = time.time()
        rews_all = []
        max_iters = 100000
        X, Y = self.get_batch('train') # fetch the very first batch
        t0  = time.time()
        for iter in range(max_iters):
            
            states, log_probs, log_probs_reference, rewards, advantages = model.generate(
                X, self.block_size, self.device, self.block_size, reward_model=reward_model, hard_code_reward=self.config['hard_code_reward'])

            # minus KL divergence
            rets = advantages * log_probs.squeeze() - 0.05 * (log_probs - log_probs_reference)
            actor_loss = -rets.sum()
            actor_optimizer.zero_grad(set_to_none=True)
            actor_loss.backward()
            actor_optimizer.step()

            reward_mean = rewards.mean().detach()
            rews_all.append(reward_mean.cpu().numpy())

            # wandb log
            if self.wandb_log and self.master_process:
                wandb.log({
                    "iter": iter,
                    "rl/actor_loss": actor_loss.item(),
                    "rl/mean_reward": reward_mean.item(),
                })

            # chpkt
            if (iter + 1) % 500 == 0 and self.master_process:
                ckpt = {
                    "model": model.state_dict(),
                    "optimizer": actor_optimizer.state_dict(),
                    "iter": iter,
                    "config": self.config,
                    "model_args": self.model_args,
                }
                ckpt_path = os.path.join(rl_out_dir, f"ckpt_{iter+1:06d}.pt")
                print(f"[PolicyGradientTrainer] Saving RL checkpoint to {ckpt_path}")
                torch.save(ckpt, ckpt_path)

            if iter % 1000 == 0:
                t1 = time.time()
                print(f'iter: {iter}, time: {t1-t0}')
                # print(actor_loss, critic_loss)
                print(f'Actor loss: {actor_loss}, iter: {iter}')
                print(f'rets: {np.mean(rews_all[-1000:])}')
                current_time = time.time()
                # print(current_time - last_time)
                last_time = current_time
                text = model.generate(X, self.block_size, self.device, self.block_size,reward_model=reward_model)[0]
                for i in range(1):
                    text_i = text[i,:]
                    # print(reward(text_i))
                    try:
                        print(self.enc.decode(text_i.tolist()))
                    except:
                        continue 


class GumbelTrainer(Trainer):
    def __init__(self, config):
        super().__init__(config)
        import tiktoken
        self.enc = tiktoken.get_encoding("gpt2")
        self.mode = 'RL'
    
    def train(self):

        self.setup_ddp()

        ctx, meta_vocab_size = self.setup()

        # wtf
        self.init_from = 'resume'
        print(f"[GumbelTrainer] Forcing init_from=resume, loading LM from {self.out_dir}")
        model = self.init_model()

        rl_model = RLHF(model, self.mode, discrete_reward=self.config['discrete_reward'])

        # if self.config['init_multihead_from'] == 'scratch':
        #     print("initializing multihead from scratch")
        # else:
        #     if self.config['init_multihead_from'] == 'resume':
        #         print(f"Resuming training from {self.config['out_dir']}")
        #         # resume training from a checkpoint.
        #         ckpt_path = os.path.join(self.config['out_dir'], 'ckpt.pt')
        #         checkpoint = torch.load(ckpt_path, map_location=self.device)      
        #         state_dict = checkpoint['model']
        #         # fix the keys of the state dictionary :(
        #         # honestly no idea how checkpoints sometimes get this prefix, have to debug more
        #         unwanted_prefix = '_orig_mod.'
        #         for k,v in list(state_dict.items()):
        #             if k.startswith(unwanted_prefix):
        #                 state_dict[k[len(unwanted_prefix):]] = state_dict.pop(k)
        #         model.load_state_dict(state_dict)

        separate_reward_model = True     
        if separate_reward_model:
            print('Reward model instantiated as copy')
            import copy
            reward_model = copy.deepcopy(model)

            print(f"Resuming reward model from {self.config['out_dir_multihead']}")

            reward_model = RLHF(reward_model, 'reward', discrete_reward=self.config['discrete_reward'])

            # resume training from checkpoint.
            ckpt_path = os.path.join(self.config['out_dir_multihead'], 'ckpt.pt')
            checkpoint = torch.load(ckpt_path, map_location=self.device)      
            state_dict = checkpoint['model']
            # fix the keys of the state dictionary :(
            # honestly no idea how checkpoints sometimes get this prefix, have to debug more
            unwanted_prefix = '_orig_mod.'
            for k,v in list(state_dict.items()):
                if k.startswith(unwanted_prefix):
                    state_dict[k[len(unwanted_prefix):]] = state_dict.pop(k)
            reward_model.load_state_dict(state_dict)
        else:
            reward_model = rl_model
        rl_model.to(self.device)
        reward_model.to(self.device)

        gumbel_optimizer = torch.optim.AdamW(rl_model.model.policy_head.parameters(), lr=1e-3)

        # initialize a GradScaler. If enabled=False scaler is a no-op
        scaler = torch.cuda.amp.GradScaler(enabled=False)

        # wandb
        if self.wandb_log and self.master_process:
            wandb.init(project=self.wandb_project, name=self.wandb_run_name, config=self.config)

        rl_out_dir = "out-rl"
        if self.master_process:
            os.makedirs(rl_out_dir, exist_ok=True)

        last_time = time.time()
        rews_all = []
        max_iters = 100000     
        
        X, Y = self.get_batch('train') # fetch the very first batch

        X = X[:, :1].to(self.device)  # prompt from first training token of the sample


        t0  = time.time()
        for iter in range(max_iters):
            
            for micro_step in range(self.gradient_accumulation_steps):
                if self.ddp:
                    # in DDP training we only need to sync gradients at the last micro step.
                    # the official way to do this is with model.no_sync() context manager, but
                    # I really dislike that this bloats the code and forces us to repeat code
                    # looking at the source of that context manager, it just toggles this variable
                    rl_model.require_backward_grad_sync = (micro_step == self.gradient_accumulation_steps - 1)
                with ctx:
                    states, rewards = rl_model.generate_gumbel(X, self.config['episode_length'], self.device, self.block_size, reward_model=reward_model)
                    mean_reward = rewards.mean()
                    loss = -mean_reward
                    # backward pass (no real scaling since enabled=False)
                    scaler.scale(loss).backward()

            # clip the gradient
            if self.grad_clip != 0.0:
                scaler.unscale_(gumbel_optimizer)
                torch.nn.utils.clip_grad_norm_(rl_model.parameters(), self.grad_clip)
            # step the optimizer and scaler if training in fp16
            scaler.step(gumbel_optimizer)
            scaler.update()
            # flush the gradients as soon as we can, no need for this memory anymore
            gumbel_optimizer.zero_grad(set_to_none=True)

            rews_all.append(mean_reward.detach().cpu().numpy())

            # wandb
            if self.wandb_log and self.master_process:
                wandb.log({
                    "iter": iter,
                    "rl/loss": loss.item(),
                    "rl/mean_reward": mean_reward.item(),
                })

            if (iter + 1) % 500 == 0 and self.master_process:
                ckpt = {
                    "model": rl_model.state_dict(),
                    "optimizer": gumbel_optimizer.state_dict(),
                    "iter": iter,
                    "config": self.config,
                    "model_args": self.model_args,
                }
                ckpt_path = os.path.join(rl_out_dir, f"ckpt_{iter+1:06d}.pt")
                print(f"[GumbelTrainer] Saving RL checkpoint to {ckpt_path}")
                torch.save(ckpt, ckpt_path)

            eval_interval = self.config['eval_interval']
            if iter % eval_interval == 0:
                t1 = time.time()
                print(f'iter: {iter}, time: {t1-t0}')
                print(f'rets: {np.mean(rews_all[-eval_interval:])}')
                current_time = time.time()
                # print(current_time - last_time)
                last_time = current_time
                text = rl_model.generate(X, self.config['episode_length'], self.device, self.block_size, reward_model=reward_model)[0]
                for i in range(1):
                    text_i = text[i,:]
                    # print(reward(text_i))
                    try:
                        print(self.enc.decode(text_i.tolist()))
                    except:
                        continue 
