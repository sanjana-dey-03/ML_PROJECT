from stable_baselines3 import PPO
from microgrid_env import MicrogridEnv
from grid import get_price

model = PPO.load("microgrid_ppo")

env = MicrogridEnv()
obs, _ = env.reset()

print("\nSMART MICROGRID LIVE SIMULATION\n")

print("Hour | Solar | EV Load | Price | Battery SOC | Grid Import | Action")
print("-------------------------------------------------------------------")

done = False

# ---- metrics ----
total_solar = 0
solar_used = 0
solar_curtailment = 0
peak_grid_load = 0

while not done:

    hour = env.current_hour

    solar = env.solar[hour]
    ev = env.ev_load[hour]
    soc = env.battery.soc
    price = get_price(hour)

    action, _ = model.predict(obs, deterministic=True)

    action_name = {
        0: "Idle",
        1: "Charge",
        2: "Discharge"
    }[int(action)]

    # ----- energy flow -----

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

    print(
        f"{hour:>4} | "
        f"{round(solar,2):>5} | "
        f"{round(ev,2):>7} | "
        f"{price:>5} | "
        f"{round(soc,2):>11} | "
        f"{round(grid_to_ev,2):>11} | "
        f"{action_name}"
    )

    print(
        "   Energy Flow → ",
        f"Solar→EV:{round(solar_to_ev,2)}  ",
        f"Battery→EV:{round(battery_to_ev,2)}  ",
        f"Grid→EV:{round(grid_to_ev,2)}"
    )


# ---- final metrics ----

renewable_utilization = (solar_used / total_solar) * 100 if total_solar > 0 else 0
battery_health = env.battery.health

print("\n================ FINAL METRICS ================")

print("Total Grid Cost:", round(env.total_cost,2))
print("Total Carbon Emissions:", round(env.total_emissions,2), "kg CO2")

print("\nPeak Grid Load:", round(peak_grid_load,2), "kW")
print("Renewable Utilization:", round(renewable_utilization,2), "%")
print("Solar Curtailment:", round(solar_curtailment,2), "kWh")
print("Battery Health:", round(battery_health,2), "%")