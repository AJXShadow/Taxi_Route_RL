import random
import numpy as np
import gymnasium as gym
from hyper_parameters import *

class Agent:
    def __init__(self, env_name="Taxi-v3", render_mode='rgb_array'):
        self.env = gym.make(env_name, render_mode=render_mode)
        self.num_actions = self.env.action_space.n
        self.num_states = self.env.observation_space.n
        self.q_table = np.zeros((self.num_states, self.num_actions))
        self.epsilon = epsilon
        self.alpha = alpha
        self.gamma = gamma
        self.min_epsilon = min_epsilon
        self.epsilon_decay = epsilon_decay
        self.max_action = max_action
    
    def epsilon_greedy(self, state):
        if np.random.rand() < self.epsilon:
            return self.env.action_space.sample()
        else:
            return np.argmax(self.q_table[state])
    
    def q_table_update(self, state, action, reward, next_state):
        old_value = self.q_table[state, action]
        next_max = np.max(self.q_table[next_state])
        self.q_table[state, action] = (1 - self.alpha) * old_value + self.alpha * (reward + self.gamma * next_max)
    
    def train(self, num_episodes):
        episode_total_reward = []
        for episode in range(num_episodes):
            state, info = self.env.reset()
            episode_reward = 0
            for step in range(self.max_action):
                action = self.epsilon_greedy(state)
                next_state, reward, terminated, truncated, info = self.env.step(action)
                self.q_table_update(state, action, reward, next_state)
                state = next_state
                episode_reward += reward
                if terminated:
                    break
            self.epsilon = max(self.min_epsilon, self.epsilon - self.epsilon_decay)
            episode_total_reward.append(episode_reward)
            print(f"Episode {episode + 1}/{num_episodes} - Reward: {episode_reward}")
        
        policy = {state: np.argmax(self.q_table[state]) for state in range(self.num_states)}
        return policy, episode_total_reward
    
    def test(self, num_episodes, policy):
        for episode in range(num_episodes):
            state, info = self.env.reset()
            episode_reward = 0
            for step in range(self.max_action):
                action = policy[state]
                state, reward, terminated, truncated, info = self.env.step(action)
                episode_reward += reward
                self.env.render()
                if terminated:
                    break
            print(f"Test Episode {episode + 1}: Reward = {episode_reward}")
