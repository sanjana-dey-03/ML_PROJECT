import os
print("Current Working Directory:", os.getcwd())


from stable_baselines3 import PPO
from microgrid_env import MicrogridEnv

env = MicrogridEnv()

model = PPO("MlpPolicy", env, verbose=1)

model.learn(total_timesteps=100000)

model.save("microgrid_ppo")

print("Training Complete")