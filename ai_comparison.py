from stable_baselines3 import PPO
from microgrid_env import MicrogridEnv
import matplotlib.pyplot as plt
import random

# -------- RANDOM POLICY --------

env_random = MicrogridEnv()
obs, _ = env_random.reset()

grid_random = 0

done = False

while not done:

    action = random.choice([0,1,2])

    hour = env_random.current_hour
    solar = env_random.solar[hour]
    ev = env_random.ev_load[hour]

    grid_random += max(ev - solar, 0)

    obs, reward, terminated, truncated, _ = env_random.step(action)

    done = terminated or truncated


# -------- RL POLICY --------

model = PPO.load("microgrid_ppo")

env_rl = MicrogridEnv()
obs, _ = env_rl.reset()

grid_rl = 0

done = False

while not done:

    action, _ = model.predict(obs, deterministic=True)

    hour = env_rl.current_hour
    solar = env_rl.solar[hour]
    ev = env_rl.ev_load[hour]

    grid_rl += max(ev - solar, 0)

    obs, reward, terminated, truncated, _ = env_rl.step(action)

    done = terminated or truncated


# -------- GRAPH --------

labels = ["Random Policy", "RL Controller"]
values = [grid_random, grid_rl]

plt.figure()
plt.bar(labels, values)

plt.title("Grid Energy Usage: Random vs RL Controller")
plt.ylabel("Grid Energy (kWh)")

plt.show()