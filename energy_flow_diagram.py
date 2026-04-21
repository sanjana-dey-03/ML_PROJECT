from stable_baselines3 import PPO
from microgrid_env import MicrogridEnv
import matplotlib.pyplot as plt

model = PPO.load("microgrid_ppo")

env = MicrogridEnv()
obs, _ = env.reset()

solar_flow = []
battery_flow = []
grid_flow = []
hours = []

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

    solar_flow.append(solar_to_ev)
    battery_flow.append(battery_to_ev)
    grid_flow.append(grid_to_ev)

    hours.append(hour)

    obs, reward, terminated, truncated, _ = env.step(action)

    done = terminated or truncated


plt.figure(figsize=(11,6))

plt.stackplot(
    hours,
    solar_flow,
    battery_flow,
    grid_flow,
    labels=["Solar → EV", "Battery → EV", "Grid → EV"],
    alpha=0.9
)

plt.title("Daily Energy Flow in Smart Microgrid", fontsize=15)

plt.xlabel("Hour of Day", fontsize=12)
plt.ylabel("Energy Supply (kWh)", fontsize=12)

plt.xticks(range(0,24,2))

plt.grid(True, linestyle="--", alpha=0.5)

plt.legend(loc="upper left")

plt.tight_layout()

plt.show()