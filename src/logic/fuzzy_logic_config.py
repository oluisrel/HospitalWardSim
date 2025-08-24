# src/logic/fuzzy_logic_config.py

"""
This file contains the dictionaries that define the Fuzzy Inference System
for the Nurse Agent's decision-making process, as planned for Phase 2.
(Enhanced with additional variables and more granular rules).
"""
import numpy as np

# ============================================================================
# == 1. Antecedents (Inputs)
# ============================================================================

fuzzy_antecedents = {
    "nurse_fatigue": {
        "universe": np.arange(0, 1.01, 0.01),
        "terms": {
            "low":      ["trapmf", [0, 0, 0.2, 0.4]],
            "moderate": ["trimf",  [0.2, 0.5, 0.8]],
            "high":     ["trapmf", [0.6, 0.8, 1, 1]]
        }
    },
    "patient_acuity": {
        "universe": np.arange(0, 11, 1),
        "terms": {
            "stable":   ["trapmf", [0, 0, 1, 3]],
            "watch":    ["trimf",  [2, 5, 8]],
            "critical": ["trapmf", [7, 9, 10, 10]]
        }
    },
    "task_complexity": {
        "universe": np.arange(0, 1.01, 0.01),
        "terms": {
            "low":      ["trapmf", [0, 0, 0.2, 0.4]],
            "medium":   ["trimf",  [0.2, 0.5, 0.8]],
            "high":     ["trapmf", [0.6, 0.8, 1, 1]]
        }
    },
    "walking_distance": {
        "universe": np.arange(0, 51, 1),
        "terms": {
            "near":     ["trapmf", [0, 0, 5, 15]],
            "medium":   ["trimf",  [10, 20, 30]],
            "far":      ["trapmf", [25, 35, 50, 50]]
        }
    },
    "task_queue_length": {
        "universe": np.arange(0, 11, 1),
        "terms": {
            "empty":    ["trapmf", [0, 0, 1, 2]],
            "moderate": ["trimf",  [1, 3, 5]],
            "full":     ["trapmf", [4, 6, 10, 10]]
        }
    },
    "environmental_noise": {
        "universe": np.arange(40, 91, 1),
        "terms": {
            "quiet":    ["trapmf", [40, 40, 50, 60]],
            "moderate": ["trimf",  [55, 65, 75]],
            "loud":     ["trapmf", [70, 80, 90, 90]]
        }
    }
}

# ============================================================================
# == 2. Consequents (Outputs)
# ============================================================================

fuzzy_consequents = {
    "task_priority": {
        "universe": np.arange(0, 101, 1),
        "terms": {
            "very_low": ["trimf",  [0, 10, 20]],
            "low":      ["trimf",  [15, 30, 45]],
            "medium":   ["trimf",  [40, 55, 70]],
            "high":     ["trimf",  [65, 80, 95]],
            "urgent":   ["trapmf", [90, 98, 100, 100]]
        }
    },
    "break_desirability": {
        "universe": np.arange(0, 11, 1),
        "terms": {
            "low":      ["trapmf", [0, 0, 1, 3]],
            "medium":   ["trimf",  [2, 5, 8]],
            "high":     ["trapmf", [7, 9, 10, 10]]
        }
    },
    "walking_speed": {
        "universe": np.arange(0.5, 1.51, 0.01),
        "terms": {
            "slow":     ["trapmf", [0.5, 0.5, 0.7, 0.9]],
            "normal":   ["trimf",  [0.8, 1.0, 1.2]],
            "fast":     ["trapmf", [1.1, 1.3, 1.5, 1.5]]
        }
    }
}

# ============================================================================
# == 3. Fuzzy Rules (Expanded for Granularity)
# ============================================================================

fuzzy_rules = [
    # --- Task Priority Rules ---
    {"if": [("patient_acuity", "critical")], "then": [("task_priority", "urgent")], "op": "and"},
    {"if": [("patient_acuity", "watch"), ("task_complexity", "high")], "then": [("task_priority", "high")], "op": "and"},
    {"if": [("patient_acuity", "watch"), ("nurse_fatigue", "low")], "then": [("task_priority", "high")], "op": "and"},
    {"if": [("patient_acuity", "watch"), ("nurse_fatigue", "moderate")], "then": [("task_priority", "medium")], "op": "and"},
    {"if": [("patient_acuity", "stable"), ("task_complexity", "high")], "then": [("task_priority", "medium")], "op": "and"},
    {"if": [("patient_acuity", "stable"), ("task_complexity", "medium"), ("walking_distance", "near")], "then": [("task_priority", "medium")], "op": "and"},
    {"if": [("patient_acuity", "stable"), ("task_complexity", "medium"), ("walking_distance", "medium")], "then": [("task_priority", "low")], "op": "and"},
    {"if": [("patient_acuity", "stable"), ("task_complexity", "medium"), ("walking_distance", "far")], "then": [("task_priority", "low")], "op": "and"},
    {"if": [("patient_acuity", "stable"), ("nurse_fatigue", "high")], "then": [("task_priority", "low")], "op": "and"},
    {"if": [("patient_acuity", "stable"), ("task_queue_length", "full")], "then": [("task_priority", "very_low")], "op": "and"},
    {"if": [("task_complexity", "low")], "then": [("task_priority", "very_low")], "op": "and"},
    
    # --- Break Desirability Rules ---
    {"if": [("nurse_fatigue", "high")], "then": [("break_desirability", "high")], "op": "and"},
    {"if": [("nurse_fatigue", "moderate"), ("environmental_noise", "loud")], "then": [("break_desirability", "high")], "op": "and"},
    # --- FIX: Added missing rule for moderate noise ---
    {"if": [("nurse_fatigue", "moderate"), ("environmental_noise", "moderate")], "then": [("break_desirability", "medium")], "op": "and"},
    {"if": [("nurse_fatigue", "moderate"), ("environmental_noise", "quiet")], "then": [("break_desirability", "medium")], "op": "and"},
    {"if": [("nurse_fatigue", "low")], "then": [("break_desirability", "low")], "op": "and"},

    # --- Walking Speed Rules ---
    {"if": [("nurse_fatigue", "high")], "then": [("walking_speed", "slow")], "op": "and"},
    {"if": [("nurse_fatigue", "moderate")], "then": [("walking_speed", "normal")], "op": "and"},
    {"if": [("nurse_fatigue", "low")], "then": [("walking_speed", "fast")], "op": "and"},
]

print("Fuzzy Logic configuration loaded.")
