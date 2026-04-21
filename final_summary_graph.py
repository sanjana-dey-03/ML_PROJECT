from stable_baselines3 import PPO
from microgrid_env import MicrogridEnv
import matplotlib.pyplot as plt

model = PPO.load("microgrid_ppo")

env = MicrogridEnv()
obs, _ = env.reset()

# ---- metrics ----
total_solar = 0
solar_used = 0
solar_curtailment = 0
peak_grid_load = 0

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

    total_solar += solar
    solar_used += solar_to_ev
    solar_curtailment += max(solar - solar_to_ev, 0)

    peak_grid_load = max(peak_grid_load, grid_to_ev)

    obs, reward, terminated, truncated, _ = env.step(action)

    done = terminated or truncated


renewable_utilization = (solar_used / total_solar) * 100 if total_solar > 0 else 0

battery_health = env.battery.health
carbon_emissions = env.total_emissions
grid_cost = env.total_cost


labels = [
    "Peak Grid Load",
    "Renewable Utilization (%)",
    "Solar Curtailment",
    "Battery Health (%)",
    "Carbon Emissions",
    "Grid Cost"
]

values = [
    peak_grid_load,
    renewable_utilization,
    solar_curtailment,
    battery_health,
    carbon_emissions,
    grid_cost
]


plt.figure(figsize=(10,6))

bars = plt.bar(labels, values)

plt.title("Smart Microgrid Performance Summary", fontsize=16)

plt.xticks(rotation=25, ha="right")


for bar in bars:
    height = bar.get_height()
    plt.text(
        bar.get_x() + bar.get_width()/2,
        height,
        f"{round(height,2)}",
        ha='center',
        va='bottom'
    )

plt.ylabel("Metric Value")

plt.tight_layout()

plt.show()