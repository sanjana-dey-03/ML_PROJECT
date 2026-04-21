from stable_baselines3 import PPO
from microgrid_env import MicrogridEnv
import matplotlib.pyplot as plt
import random

# -------- RANDOM POLICY --------
env_random = MicrogridEnv()
obs, _ = env_random.reset()
done = False

while not done:
    action = random.choice([0,1,2])
    obs, reward, terminated, truncated, _ = env_random.step(action)
    done = terminated or truncated

random_cost = env_random.total_cost


# -------- PPO POLICY TEST --------
model = PPO.load("microgrid_ppo")

env = MicrogridEnv()
obs, _ = env.reset()
done = False

battery_soc = []
solar_history = []
ev_history = []
grid_cost = []

while not done:
    action, _ = model.predict(obs, deterministic=True)

    solar_history.append(env.solar[env.current_hour])
    ev_history.append(env.ev_load[env.current_hour])
    battery_soc.append(env.battery.soc)

    obs, reward, terminated, truncated, _ = env.step(action)
    done = terminated or truncated

ppo_cost = env.total_cost


print("Random Cost:", random_cost)
print("PPO Cost:", ppo_cost)


# -------- GRAPH 1: BATTERY SOC --------
plt.figure()
plt.plot(battery_soc)
plt.title("Battery State of Charge (SOC)")
plt.xlabel("Hour")
plt.ylabel("SOC")
plt.show()


# -------- GRAPH 2: SOLAR vs EV LOAD --------
plt.figure()
plt.plot(solar_history, label="Solar Generation")
plt.plot(ev_history, label="EV Demand")
plt.title("Solar Generation vs EV Demand")
plt.xlabel("Hour")
plt.ylabel("Power")
plt.legend()
plt.show()


# -------- GRAPH 3: COST COMPARISON --------
plt.figure()
plt.bar(["Random Policy", "PPO Controller"], [random_cost, ppo_cost])
plt.title("Grid Cost Comparison")
plt.ylabel("Total Cost")
plt.show()