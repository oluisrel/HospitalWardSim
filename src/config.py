# src/config.py

"""
Central configuration file for the Hospital Ward Simulation project.
PHASE 6: SENSITIVITY ANALYSIS CONFIGURATION
AGENT LOGIC: Using Fuzzy-Logic agent to avoid LLM rate limits.
"""

# --- Phase Control ---
CURRENT_PHASE = 6

# --- Experiment Selection ---
# Choose one: 'CONTROL', 'STAFFING_REDUCTION', 'BAD_STAFF_ROOM', 'SUPPLY_RUN'
ACTIVE_EXPERIMENT = 'SUPPLY_RUN' 

# ============================================================================
# == SENSITIVITY ANALYSIS PARAMETERS (DO NOT CHANGE MANUALLY)
# ============================================================================

# --- Base Configuration for All Experiments ---
AGENT_LOGIC = 'Fuzzy-Logic' 
BASE_LAYOUT = 'Nuffield'
ACTIVE_ACUITY_MIX = 'High-Stress'
PATIENT_ACUITY_MIX = {
    'Baseline': {'stable': 0.7, 'watch': 0.2, 'critical': 0.1},
    'High-Stress': {'stable': 0.3, 'watch': 0.4, 'critical': 0.3}
}
SHIFT = 'Morning'
TASK_TYPES = {
    'Wound management': {'complexity': 0.8, 'duration': 5},
    'Emotional support': {'complexity': 0.4, 'duration': 3},
    'Documentation': {'complexity': 0.2, 'duration': 4},
    'Medication Management': {'complexity': 0.6, 'duration': 2},
    'Vital signs monitoring': {'complexity': 0.3, 'duration': 1}
}
# Add Supply Run as a possible task
TASK_TYPES['Supply Run'] = {'complexity': 0.1, 'duration': 1}


# --- Default Parameters (for CONTROL scenario) ---
LAYOUT = BASE_LAYOUT
STAFFING_LEVELS = {'Morning': {'Head Nurse': 1, 'Nurse': 3, 'Nurse Assistant': 2}}
SUPPLY_RUN_PROBABILITY = 0.0 # No supply runs in control

# --- Experiment-Specific Overrides ---
if ACTIVE_EXPERIMENT == 'STAFFING_REDUCTION':
    print("--- ACTIVATING EXPERIMENT: STAFFING REDUCTION ---")
    STAFFING_LEVELS = {'Morning': {'Head Nurse': 1, 'Nurse': 2, 'Nurse Assistant': 2}}
elif ACTIVE_EXPERIMENT == 'BAD_STAFF_ROOM':
    print("--- ACTIVATING EXPERIMENT: BAD STAFF ROOM LOCATION ---")
    LAYOUT = 'Nuffield_Bad_Staff_Room'
elif ACTIVE_EXPERIMENT == 'SUPPLY_RUN':
    print("--- ACTIVATING EXPERIMENT: SUPPLY RUN MECHANIC ---")
    SUPPLY_RUN_PROBABILITY = 0.1 # 10% of new tasks are supply runs

# ============================================================================
# == General Simulation Settings
# ============================================================================

# --- Agent Parameters ---
NURSE_FATIGUE_RATE = 0.005
NURSE_BREAK_THRESHOLD = 0.8 
NURSE_BREAK_THRESHOLD_FUZZY = 7.5

# --- Patient & Task Parameters ---
TOTAL_DAILY_TASKS = 2000
EXTERNAL_TASK_PROBABILITY = 0.25

# --- Environment Parameters ---
GRID_CELL_TO_METER_SCALE = 2.1 

# --- Simulation Settings ---
MONTE_CARLO_RUNS = 20
SIMULATION_STEPS = 480

# --- File Paths ---
RESULTS_PATH = f'results/phase_{CURRENT_PHASE}_sensitivity_analysis/'

