import random

def generate_ev_demand():

    ev_load = [0] * 24   
    num_evs = 20         
    charging_power = 7   

    for _ in range(num_evs):

        arrival = random.randint(17, 21)   
        departure = random.randint(6, 9)   
        required_energy = random.randint(10, 25)  

        energy_per_hour = charging_power

        
        hour = arrival
        while required_energy > 0:

            ev_load[hour] += energy_per_hour
            required_energy -= energy_per_hour

            hour = (hour + 1) % 24

            if hour == departure:
                break

    return ev_load