from trainers.reward_trainer import RewardModelTrainer
import yaml

# from datasets import load_dataset  # no longer needed
from torch.utils.data import Dataset
from tqdm import tqdm
import tiktoken
import torch
import json


# with inspiration from CarperAI's trlx library

with open('config/config_reward.yaml') as f:
    conf = yaml.load(f, Loader=yaml.FullLoader)
    # nested dictionary structure
    config = {}
    for k, v in conf.items():
        for k2, v2 in v.items():
            config[k2] = v2
print(config)


def create_comparison_dataset(path="reward_dataset.jsonl"):
    """
    Build pairwise (chosen, rejected) examples from reward_dataset.jsonl.

    Each line in path is expected to be:
      {"text": "...", "reward": 0 or 1}

    We group all reward=1 as positives and reward=0 as negatives,
    then form (chosen=positive, rejected=negative) pairs and
    finally split into train/val (90/10).
    """
    positives = []
    negatives = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            text = row.get("text", "")
            r = float(row.get("reward", 0.0))
            if r >= 0.5:
                positives.append(text)
            else:
                negatives.append(text)

    n_pairs = min(len(positives), len(negatives))
    pairs = []
    for i in range(n_pairs):
        pairs.append({
            "chosen": positives[i],
            "rejected": negatives[i],
        })

    split_ix = int(0.9 * len(pairs))
    train_pairs = pairs[:split_ix]
    val_pairs = pairs[split_ix:]
    print(f"Built {len(pairs)} pairs "
          f"({len(train_pairs)} train, {len(val_pairs)} val) "
          f"from {len(positives)} positives and {len(negatives)} negatives.")
    return train_pairs, val_pairs


class PairwiseDataset(Dataset):
    def __init__(self, pairs, max_length):
        # self.chosen_input_ids = []
        # self.chosen_attn_masks = []
        # self.rejected_input_ids = []
        # self.rejected_attn_masks = []
        self.chosens = []
        self.rejecteds = []
        self.enc = tiktoken.get_encoding("gpt2")
        for pair in tqdm(pairs):
            chosen_enc = self.enc.encode(
                "<|startoftext|>" + pair['chosen'] + "<|endoftext|>",
                allowed_special="all"
            )[-max_length:]
            rejected_enc = self.enc.encode(
                "<|startoftext|>" + pair['rejected'] + "<|endoftext|>",
                allowed_special="all"
            )[-max_length:]
            self.chosens.append(chosen_enc)
            self.rejecteds.append(rejected_enc)

    def __len__(self):
        return len(self.chosens)

    def __getitem__(self, idx):
        return (
            self.chosens[idx],
            self.rejecteds[idx],
        )


class DataCollatorReward:
    def __call__(self, data):
        batch = {}
        batch["chosen_ids"] = torch.tensor([f[0] for f in data])
        batch["rejected_ids"] = torch.tensor([f[1] for f in data])
        return batch


def collate_fn(data):
    batch = {}
    batch["chosen_ids"] = torch.tensor([f[0] for f in data])
    batch["rejected_ids"] = torch.tensor([f[1] for f in data])
    return batch


data_path = "reward_dataset.jsonl"
train_pairs, val_pairs = create_comparison_dataset(data_path)

# Make pairwise datasets for training
print("Creating pairwise datasets")
train_dataset = PairwiseDataset(train_pairs, max_length=config['block_size'])
val_dataset = PairwiseDataset(val_pairs, max_length=config['block_size'])

trainer = RewardModelTrainer(config, train_dataset, val_dataset, collate_fn=collate_fn)

trainer.train()
