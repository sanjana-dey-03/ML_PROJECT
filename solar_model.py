import numpy as np

def generate_solar_profile():
    hours = np.arange(24)
    solar = []

    for t in hours:
        
        value = 50 * np.sin(np.pi * (t - 6) / 12)

        if value < 0:
            value = 0

        solar.append(round(value, 2))

    return solar