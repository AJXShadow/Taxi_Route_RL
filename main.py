from hyper_parameters import *
from Agent_Class import Agent
import numpy as np

# Create agent
agent = Agent()

# Train agent
print("Training agent...")
policy, episode_total_reward = agent.train(num_episodes)
print(f"Training completed. Final average reward: {np.mean(episode_total_reward[-100:])}.")

# Test agent
print("\nTesting agent...")
agent.test(test_episodes, policy)
