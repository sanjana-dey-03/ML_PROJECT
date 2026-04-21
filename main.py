from microgrid_env import MicrogridEnv
import random

env = MicrogridEnv()
state = env.reset()

print("Initial State:", state)

done = False

while not done:
    action = random.choice([0, 1, 2])
    state, reward, done = env.step(action)

    print("Action:", action,
          "Reward:", round(reward, 2),
          "Next State:", state)