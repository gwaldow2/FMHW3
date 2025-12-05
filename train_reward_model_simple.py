from trainers.reward_trainer import ProbRewardModelTrainer
import yaml

with open('config/config_reward.yaml') as f:
    conf = yaml.load(f, Loader=yaml.FullLoader)
    config = {}
    for k, v in conf.items():
        for k2, v2 in v.items():
            config[k2] = v2
print(config)

trainer = ProbRewardModelTrainer(config, discrete_reward=True)
trainer.train()
