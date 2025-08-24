# src/logic/fuzzy_logic.py

"""
Implements the fuzzy logic-based decision-making for nurse agents,
as specified for Phase 2 of the research plan.
"""

import numpy as np
import skfuzzy as fuzz
from skfuzzy import control as ctrl

# --- Project-specific Imports ---
from .fuzzy_logic_config import fuzzy_antecedents, fuzzy_consequents, fuzzy_rules

class FuzzyLogicDecisionMaker:
    """
    A decision-making model that uses a Fuzzy Inference System to select tasks.
    """

    def __init__(self, agent):
        self.agent = agent
        self.model = agent.model
        self._build_fuzzy_system()

    def _build_fuzzy_system(self):
        """
        Constructs the Fuzzy Inference System from the dictionaries in the config.
        """
        antecedents = {name: ctrl.Antecedent(d['universe'], name) for name, d in fuzzy_antecedents.items()}
        consequents = {name: ctrl.Consequent(d['universe'], name) for name, d in fuzzy_consequents.items()}

        for name, d in fuzzy_antecedents.items():
            for term, values in d['terms'].items():
                antecedents[name][term] = fuzz.trapmf(antecedents[name].universe, values[1]) if values[0] == 'trapmf' else fuzz.trimf(antecedents[name].universe, values[1])

        for name, d in fuzzy_consequents.items():
            for term, values in d['terms'].items():
                consequents[name][term] = fuzz.trapmf(consequents[name].universe, values[1]) if values[0] == 'trapmf' else fuzz.trimf(consequents[name].universe, values[1])

        rules = []
        for rule_def in fuzzy_rules:
            if_conditions = None
            for var, term in rule_def['if']:
                condition = antecedents[var][term]
                if if_conditions is None:
                    if_conditions = condition
                else:
                    if rule_def['op'] == 'and':
                        if_conditions &= condition
                    else: # or
                        if_conditions |= condition
            
            then_outcomes = [consequents[var][term] for var, term in rule_def['then']]
            rules.append(ctrl.Rule(if_conditions, then_outcomes))

        self.task_priority_ctrl = ctrl.ControlSystem(rules)
        self.task_priority_sim = ctrl.ControlSystemSimulation(self.task_priority_ctrl)

    def select_next_task(self):
        """
        Evaluates a pre-filtered list of candidate tasks using the fuzzy system 
        and selects the best one. This is much more efficient than evaluating all tasks.
        """
        sim = self.task_priority_sim
        
        sim.input['nurse_fatigue'] = self.agent.fatigue
        sim.input['environmental_noise'] = 65
        sim.input['patient_acuity'] = 5
        sim.input['task_complexity'] = 0.5
        sim.input['walking_distance'] = 0
        sim.input['task_queue_length'] = 0
        sim.compute()
        
        break_desire = sim.output['break_desirability']
        if break_desire > self.model.config.NURSE_BREAK_THRESHOLD_FUZZY:
            return self.create_break_task()

        pending_tasks = self.model.get_pending_tasks()
        if not pending_tasks:
            return None

        # --- OPTIMIZATION: Pre-filter tasks to create a small candidate list ---
        # 1. Find the oldest tasks
        oldest_step = min(task['creation_step'] for task in pending_tasks)
        oldest_tasks = [t for t in pending_tasks if t['creation_step'] == oldest_step]
        
        # 2. From the oldest, find the 10 closest to create a candidate list
        my_location = self.agent.pos
        oldest_tasks.sort(key=lambda t: np.linalg.norm(np.array(my_location) - np.array(t['location'])))
        candidate_tasks = oldest_tasks[:10] # Consider at most 10 candidates

        # --- Now, run the expensive fuzzy evaluation ONLY on the candidates ---
        best_task = None
        max_priority = -1

        for task in candidate_tasks:
            acuity_map = {'stable': 2, 'watch': 5, 'critical': 8}
            patient = next((p for p in self.model.patient_agents if p.unique_id == task['patient_id']), None)
            
            if patient:
                sim.input['nurse_fatigue'] = self.agent.fatigue
                sim.input['patient_acuity'] = acuity_map.get(patient.acuity, 5)
                sim.input['task_complexity'] = task['complexity']
                distance = np.linalg.norm(np.array(self.agent.pos) - np.array(task['location']))
                sim.input['walking_distance'] = distance
                sim.input['task_queue_length'] = 0 
                sim.input['environmental_noise'] = 65

                sim.compute()
                
                # Check if 'task_priority' is a valid output before accessing it
                if 'task_priority' in sim.output:
                    priority = sim.output['task_priority']
                    if priority > max_priority:
                        max_priority = priority
                        best_task = task
        
        # If no task was selected (e.g., all candidates had no priority),
        # fall back to the closest candidate to prevent getting stuck.
        if best_task is None and candidate_tasks:
            best_task = candidate_tasks[0]

        return best_task

    def create_break_task(self):
        """ Creates a pseudo-task for taking a break. """
        return {
            'id': 'BREAK',
            'type': 'Break',
            'location': self.model.staff_room_location,
            'is_break_task': True
        }
