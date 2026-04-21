import numpy as np
import gymnasium as gym
from gymnasium import spaces

from solar_model import generate_solar_profile
from ev_model import generate_ev_demand
from battery import Battery
from grid import get_price


class MicrogridEnv(gym.Env):

    def __init__(self):
        super(MicrogridEnv, self).__init__()

        self.action_space = spaces.Discrete(3)

        self.observation_space = spaces.Box(
            low=0,
            high=200,
            shape=(8,),
            dtype=np.float32
        )

        self.reset()

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        self.solar = generate_solar_profile()
        self.ev_load = generate_ev_demand()
        self.battery = Battery()

        self.current_hour = 0
        self.total_cost = 0
        self.total_emissions = 0 

        return self._get_state(), {}

    # -------- SOLAR FORECAST --------
    def forecast_solar(self):

        forecasts = []

        for i in range(1, 4):
            future_hour = self.current_hour + i
            if future_hour < 24:
                forecasts.append(self.solar[future_hour])
            else:
                forecasts.append(0)

        return np.array(forecasts)

    def _get_state(self):

        forecast = self.forecast_solar()

        return np.array([
            self.current_hour,
            float(self.solar[self.current_hour]),
            forecast[0],
            forecast[1],
            forecast[2],
            float(self.ev_load[self.current_hour]),
            float(self.battery.soc),
            float(get_price(self.current_hour))
        ], dtype=np.float32)

    def step(self, action):

        solar = float(self.solar[self.current_hour])
        demand = float(self.ev_load[self.current_hour])
        price = float(get_price(self.current_hour))

        grid_import = 0
        renewable_used = 0
        battery_used = 0

        # -------- USE SOLAR FIRST --------
        if solar >= demand:
            renewable_used = demand
            remaining_solar = solar - demand
            demand = 0
        else:
            renewable_used = solar
            demand -= solar
            remaining_solar = 0

        # -------- RL ACTION --------
        if action == 1:
            battery_used += self.battery.charge(20)

        elif action == 2:
            discharged = self.battery.discharge(20)
            demand -= discharged
            battery_used += discharged

        # -------- AUTO CHARGE WITH EXTRA SOLAR --------
        if remaining_solar > 0:
            charged = self.battery.charge(remaining_solar)
            battery_used += charged

        # -------- DISCHARGE BATTERY FOR DEMAND --------
        if demand > 0:
            discharged = self.battery.discharge(demand)
            demand -= discharged
            battery_used += discharged

        # -------- GRID IMPORT --------
        if demand > 0:
            grid_import = demand
            self.total_cost += demand * price

            # carbon emissions (0.7 kg CO2 per kWh)
            self.total_emissions += demand * 0.7

        # -------- REWARD FUNCTION --------
        reward = 0

       
        reward -= grid_import * 2

        
        reward -= grid_import * price * 0.1

        
        reward -= battery_used * 0.05

       
        reward += renewable_used * 0.1

        self.current_hour += 1
        terminated = self.current_hour >= 24
        truncated = False

        if terminated:
            return np.zeros(8, dtype=np.float32), reward, terminated, truncated, {}

        return self._get_state(), reward, terminated, truncated, {}