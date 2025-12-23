# Taxi Route RL - Q-Learning Agent

A reinforcement learning agent trained using Q-learning to solve the Taxi-v3 environment from OpenAI Gymnasium.

## Project Overview

This project implements a Q-learning algorithm to train an agent to navigate a taxi in a grid world. The agent learns optimal routes to pick up and drop off passengers by exploring the environment and updating a Q-table based on rewards.

## Files

- **Agent_Class.py** - Main Agent class with Q-learning implementation
- **hyper_parameters.py** - Configuration and hyperparameters
- **main.py** - Entry point to train and test the agent
- **functions.py** - Legacy file (Agent class moved to Agent_Class.py)

## Installation

1. Clone the repository
```bash
git clone https://github.com/YOUR_USERNAME/Taxi_Route_RL.git
cd Taxi_Route_RL
```

2. Install dependencies
```bash
pip install numpy gymnasium
```

## Usage

Run the training and testing:
```bash
python main.py
```

The agent will:
1. Train for the specified number of episodes
2. Learn optimal policies
3. Test the trained policy on test episodes

## Hyperparameters

Configure in `hyper_parameters.py`:
- **max_action** - Maximum steps per episode (100)
- **alpha** - Learning rate (0.1)
- **epsilon** - Exploration rate (1.0)
- **min_epsilon** - Minimum exploration rate (0.01)
- **epsilon_decay** - Decay rate for epsilon (0.001)
- **gamma** - Discount factor (1.0)
- **num_episodes** - Training episodes (2000)
- **test_episodes** - Testing episodes (16)

## How It Works

1. **Initialization** - Agent initializes Q-table with zeros
2. **Training** - Agent explores environment using epsilon-greedy strategy
3. **Q-Update** - Updates Q-values based on Bellman equation
4. **Policy** - Learns optimal policy from trained Q-table
5. **Testing** - Tests learned policy on new episodes

## Requirements

- Python 3.8+
- numpy
- gymnasium

## Author

Taxi Route RL Project

## License

MIT
