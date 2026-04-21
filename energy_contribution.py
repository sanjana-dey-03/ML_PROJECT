from stable_baselines3 import PPO
from microgrid_env import MicrogridEnv
import matplotlib.pyplot as plt

model = PPO.load("microgrid_ppo")

env = MicrogridEnv()
obs, _ = env.reset()

solar_used = 0
battery_used = 0
grid_used = 0

done = False

while not done:

    hour = env.current_hour

    solar = env.solar[hour]
    ev = env.ev_load[hour]
    soc = env.battery.soc

    action, _ = model.predict(obs, deterministic=True)

    solar_to_ev = min(solar, ev)

    remaining = ev - solar_to_ev

    battery_to_ev = min(remaining, soc)

    remaining -= battery_to_ev

    grid_to_ev = max(remaining, 0)

    solar_used += solar_to_ev
    battery_used += battery_to_ev
    grid_used += grid_to_ev

    obs, reward, terminated, truncated, _ = env.step(action)

    done = terminated or truncated


labels = ["Solar", "Battery", "Grid"]
values = [solar_used, battery_used, grid_used]

plt.figure()
plt.bar(labels, values)
plt.title("Energy Contribution to EV Charging")
plt.ylabel("Energy (kWh)")
plt.show()