# src/logic/rl_config.py

"""
This file centralizes all hyperparameters and settings for the Reinforcement
Learning (RL) agent model, specifically the Deep Q-Network (DQN).
"""

# --- DQN Model Architecture ---
DQN_NETWORK_LAYERS = [
    {'type': 'dense', 'units': 128, 'activation': 'relu'},
    {'type': 'dense', 'units': 128, 'activation': 'relu'},
]

# --- Action Space ---
# The maximum number of actions the DQN model can predict. This should be set
# higher than the maximum likely number of concurrent tasks.
MAX_ACTION_SPACE_SIZE = 50

# --- Training Hyperparameters ---
LEARNING_RATE = 0.001
GAMMA = 0.95

# --- Exploration-Exploitation Strategy (Epsilon-Greedy) ---
EPSILON_START = 1.0
EPSILON_END = 0.01
EPSILON_DECAY = 0.995

# --- Replay Buffer ---
BUFFER_SIZE = 10000
BATCH_SIZE = 64

# --- Training Schedule ---
TARGET_UPDATE_FREQUENCY = 100

print("Reinforcement Learning (DQN) configuration loaded.")
