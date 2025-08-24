# src/logic/rl_policy.py

"""
Implements the Reinforcement Learning (RL) based decision-making for nurse agents.
"""

import numpy as np
import random
from collections import deque
import tensorflow as tf
from tensorflow.keras import layers, models, optimizers
import os

# --- Project-specific Imports ---
from . import rl_config as cfg

class DQN:
    """
    Deep Q-Network class that builds, trains, and uses a neural network.
    """
    def __init__(self, state_size, action_size):
        self.state_size = state_size
        self.action_size = action_size
        self.memory = deque(maxlen=cfg.BUFFER_SIZE)
        self.gamma = cfg.GAMMA
        self.epsilon = cfg.EPSILON_START
        self.epsilon_eval = 0.05
        self.model = self._build_model()
        self.target_model = self._build_model()
        self.update_target_model()

    def _build_model(self):
        """Builds the Keras neural network model."""
        model = models.Sequential()
        model.add(layers.Input(shape=(self.state_size,)))
        for layer_cfg in cfg.DQN_NETWORK_LAYERS:
            model.add(layers.Dense(units=layer_cfg['units'], activation=layer_cfg['activation']))
        model.add(layers.Dense(self.action_size, activation='linear'))
        model.compile(loss='mse', optimizer=optimizers.Adam(learning_rate=cfg.LEARNING_RATE))
        return model

    def load(self, model_path):
        """Loads pre-trained weights."""
        if os.path.exists(model_path):
            print(f"Loading trained model weights from {model_path}")
            self.model.load_weights(model_path)
            self.target_model.load_weights(model_path)
            self.epsilon = self.epsilon_eval
        else:
            print(f"Warning: No trained model found at {model_path}. Using random initialization.")

    def update_target_model(self):
        """Copies weights from the policy model to the target model."""
        self.target_model.set_weights(self.model.get_weights())

    def remember(self, state, action, reward, next_state, done):
        """Stores an experience in the replay buffer."""
        self.memory.append((state, action, reward, next_state, done))

    def act(self, state, use_eval_epsilon=False):
        """Selects an action using an epsilon-greedy policy."""
        epsilon_to_use = self.epsilon_eval if use_eval_epsilon else self.epsilon
        if np.random.rand() <= epsilon_to_use:
            return random.randrange(self.action_size)
        act_values = self.model.predict(state, verbose=0)
        return np.argmax(act_values[0])

    def replay(self):
        """
        Trains the network on a randomly sampled batch of experiences from the replay buffer.
        This version is vectorized for performance.
        """
        if len(self.memory) < cfg.BATCH_SIZE:
            return

        minibatch = random.sample(self.memory, cfg.BATCH_SIZE)
        
        # --- Vectorized Prediction ---
        states = np.array([i[0] for i in minibatch]).reshape(cfg.BATCH_SIZE, self.state_size)
        next_states = np.array([i[3] for i in minibatch]).reshape(cfg.BATCH_SIZE, self.state_size)

        current_q_values = self.model.predict(states, verbose=0)
        future_q_values = self.target_model.predict(next_states, verbose=0)

        # --- Update Q-values based on the Bellman equation ---
        for index, (state, action, reward, next_state, done) in enumerate(minibatch):
            if not done:
                new_q = reward + self.gamma * np.amax(future_q_values[index])
            else:
                new_q = reward
            
            current_q_values[index][action] = new_q
        
        # --- Single Batch Train ---
        self.model.fit(states, current_q_values, epochs=1, verbose=0)

        if self.epsilon > cfg.EPSILON_END:
            self.epsilon *= cfg.EPSILON_DECAY


class RLDecisionMaker:
    """
    Decision-making model that uses the DQN to select the best action for the nurse agent.
    """
    def __init__(self, agent, state_size, action_size, model_path=None):
        self.agent = agent
        self.model = agent.model if agent is not None else None
        self.dqn = DQN(state_size, action_size)
        if model_path:
            self.dqn.load(model_path)

    def get_state(self):
        """Constructs the current state vector for the agent."""
        if self.model is None:
            return np.zeros((1, self.dqn.state_size))

        state = np.array([
            self.agent.fatigue,
            self.agent.pos[0] / self.model.grid.width,
            self.agent.pos[1] / self.model.grid.height,
            len(self.model.tasks) / 50.0
        ])
        return np.reshape(state, [1, len(state)])

    def select_next_task(self):
        """Uses the DQN to select the best available task."""
        state = self.get_state()
        pending_tasks = self.model.get_pending_tasks()
        
        num_valid_actions = len(pending_tasks) + 2

        epsilon_to_use = self.dqn.epsilon_eval if 'weights' in (getattr(self.dqn.model, 'name', '') or '') else self.dqn.epsilon
        if np.random.rand() <= epsilon_to_use:
            action_index = random.randrange(num_valid_actions)
        else:
            all_q_values = self.dqn.model.predict(state, verbose=0)[0]
            valid_q_values = all_q_values[:num_valid_actions]
            action_index = np.argmax(valid_q_values)

        if action_index < len(pending_tasks):
            return pending_tasks[action_index], action_index
        elif action_index == len(pending_tasks):
            return self.create_break_task(), action_index
        else:
            return None, action_index

    def create_break_task(self):
        """Creates a pseudo-task for taking a break."""
        return {
            'id': 'BREAK', 'type': 'Break',
            'location': self.model.staff_room_location, 'is_break_task': True
        }

    def learn(self, state, action_index, reward, next_state, done):
        """Feeds an experience back to the DQN."""
        self.dqn.remember(state, action_index, reward, next_state, done)
        self.dqn.replay()
