# train_rl_agent.py

"""
This script is the control center for training the Deep Q-Network (DQN) agents
for each of the four ward layouts.
"""

import os
import sys
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import argparse

# --- Add the 'src' directory to the Python path ---
module_path = os.path.abspath(os.path.join('src'))
if module_path not in sys.path:
    sys.path.append(module_path)

# --- Project-specific Imports ---
from simulation.model import WardModel
from logic.rl_policy import RLDecisionMaker
from logic import rl_config
import config as main_config
from simulation.agents import NurseAgent

def train_agent(layout_to_train):
    """
    Main function to handle the training loop for a given layout.
    """
    # --- Step 1: Define Training Parameters ---
    TRAINING_EPISODES = 500
    SIMULATION_STEPS_PER_EPISODE = 480

    # --- Configure the simulation for RL training ---
    main_config.AGENT_LOGIC = 'RL-Policy'
    main_config.LAYOUT = layout_to_train
    
    # --- Define paths ---
    MODEL_SAVE_PATH = f"./models/rl_policy/"
    PLOT_SAVE_PATH = f"./plots/rl_training/"
    os.makedirs(MODEL_SAVE_PATH, exist_ok=True)
    os.makedirs(PLOT_SAVE_PATH, exist_ok=True)
    
    MODEL_FILE = os.path.join(MODEL_SAVE_PATH, f"dqn_{layout_to_train.lower()}_weights.h5")
    PLOT_FILE = os.path.join(PLOT_SAVE_PATH, f"training_progress_{layout_to_train.lower()}.png")

    print(f"--- SETUP COMPLETE ---")
    print(f"Training agent for layout: {layout_to_train}")

    # --- Step 2: The Training Loop ---
    print("\nInitializing RL agent...")
    state_size = 4
    action_size = rl_config.MAX_ACTION_SPACE_SIZE
    rl_decision_maker = RLDecisionMaker(agent=None, state_size=state_size, action_size=action_size)

    episode_rewards = []

    print("--- Starting Training Loop ---")
    for episode in range(TRAINING_EPISODES):
        model = WardModel(main_config)
        
        nurse_agents = [agent for agent in model.schedule.agents if isinstance(agent, NurseAgent)]
        if not nurse_agents:
            print(f"Skipping Episode {episode+1}: No nurse agents were created.")
            continue
        main_nurse = nurse_agents[0]
        rl_decision_maker.agent = main_nurse
        rl_decision_maker.model = model

        total_reward = 0
        
        for step in range(SIMULATION_STEPS_PER_EPISODE):
            current_state = rl_decision_maker.get_state()
            
            chosen_task, action_index = rl_decision_maker.select_next_task()
            
            for nurse in nurse_agents:
                nurse.current_task_from_rl = chosen_task
            
            model.step()
            
            reward = model.calculate_reward(main_nurse, action_index) 
            next_state = rl_decision_maker.get_state()
            done = (step == SIMULATION_STEPS_PER_EPISODE - 1)
            
            # --- FIX: Add a safety check before learning ---
            # Only learn if the chosen action is within the fixed model's action space
            if action_index < rl_config.MAX_ACTION_SPACE_SIZE:
                rl_decision_maker.learn(current_state, action_index, reward, next_state, done)
            
            total_reward += reward

        episode_rewards.append(total_reward)
        
        if (episode + 1) % 10 == 0:
            rl_decision_maker.dqn.update_target_model()
            print(f"Episode: {episode+1}/{TRAINING_EPISODES}, Total Reward: {total_reward:.2f}, Epsilon: {rl_decision_maker.dqn.epsilon:.2f}")

    rl_decision_maker.dqn.model.save_weights(MODEL_FILE)
    print(f"\n--- TRAINING COMPLETE ---")
    print(f"Model weights saved to {MODEL_FILE}")

    # --- Step 3: Visualize and Save Training Progress ---
    print(f"Saving training progress plot to {PLOT_FILE}")
    plt.figure(figsize=(12, 6))
    plt.plot(episode_rewards)
    plt.title(f'DQN Training Progress for {layout_to_train} Layout', fontsize=16)
    plt.xlabel('Episode', fontsize=12)
    plt.ylabel('Total Reward per Episode', fontsize=12)
    plt.grid(True)

    moving_avg = pd.Series(episode_rewards).rolling(window=50).mean()
    plt.plot(moving_avg, color='red', linewidth=2, label='50-Episode Moving Average')
    plt.legend()
    
    plt.savefig(PLOT_FILE)
    plt.close()
    print("--- Script Finished ---")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Train a Reinforcement Learning agent for the Hospital Ward Simulation.")
    parser.add_argument("--layout", type=str, required=True, choices=['Corridor', 'Nuffield', 'Racetrack', 'Radial'], help="The name of the ward layout to train the agent on.")
    args = parser.parse_args()
    
    train_agent(args.layout)
