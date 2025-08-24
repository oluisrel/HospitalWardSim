# src/main.py

import argparse
import pandas as pd
import os
import datetime
import numpy as np
import json

# --- Project-specific Imports ---
import config
from simulation.model import WardModel
from simulation.environments import LAYOUTS

# ============================================================================
# == Main Execution Block
# ============================================================================

def run_monte_carlo_simulations(cfg):
    """
    Runs a full Monte Carlo simulation batch, saving detailed data.
    """
    print(f"--- Starting Phase {cfg.CURRENT_PHASE}: Monte Carlo Simulation Execution ---")
    
    # Create a master results folder for this entire batch run
    timestamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    batch_results_folder = os.path.join(cfg.RESULTS_PATH, f"run_{timestamp}")
    os.makedirs(batch_results_folder, exist_ok=True)
    
    # --- Loop through each layout ---
    for layout_name in LAYOUTS.keys():
        print(f"\n--- Testing Layout: {layout_name} ---")
        cfg.LAYOUT = layout_name
        
        layout_folder = os.path.join(batch_results_folder, layout_name)
        os.makedirs(layout_folder, exist_ok=True)
        
        # --- Run the simulation N times ---
        for i in range(cfg.MONTE_CARLO_RUNS):
            model = WardModel(cfg)
            for _ in range(cfg.SIMULATION_STEPS):
                model.step()
            
            run_folder = os.path.join(layout_folder, f"run_{i+1}")
            os.makedirs(run_folder, exist_ok=True)

            completed_tasks_df = pd.DataFrame(model.completed_tasks)
            completed_tasks_df.to_csv(os.path.join(run_folder, "completed_tasks.csv"), index=False)

            model_df = model.datacollector.get_model_vars_dataframe()
            model_df.to_csv(os.path.join(run_folder, "model_data.csv"))

            if (i + 1) % 5 == 0:
                print(f"  ...run {i+1}/{cfg.MONTE_CARLO_RUNS} complete.")
        
        print(f"--- Completed all runs for {layout_name} ---")

    print("\n\n--- All simulations complete. ---")
    print(f"Results for this batch are saved in: {batch_results_folder}")
    print("Please run analysis.py on this folder to generate visualizations.")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Run the Hospital Ward Simulation.")
    parser.add_argument("--runs", type=int, default=config.MONTE_CARLO_RUNS, help="Number of Monte Carlo runs per layout.")
    parser.add_argument("--steps", type=int, default=config.SIMULATION_STEPS, help="The number of steps per simulation run.")
    args = parser.parse_args()

    config.MONTE_CARLO_RUNS = args.runs
    config.SIMULATION_STEPS = args.steps

    run_monte_carlo_simulations(config)
