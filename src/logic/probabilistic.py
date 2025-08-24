# src/logic/probabilistic.py

"""
Implements a role-specific probabilistic decision-making model for nurse agents,
based on empirical data from the Nazarian thesis.
"""

import numpy as np
from data.journey_data import JOURNEY_PROBABILITIES

class ProbabilisticDecisionMaker:
    """
    Selects tasks based on a probability distribution that is specific
    to the nurse's role (e.g., Head Nurse, Nurse Assistant).
    """

    def __init__(self, agent):
        self.agent = agent
        self.model = agent.model
        # Get the probability table for this agent's specific role
        self.role_probabilities = JOURNEY_PROBABILITIES.get(self.agent.nurse_type, {})

    def select_next_task(self):
        """
        Selects a task based on role-specific weighted probabilities.
        """
        if self.agent.fatigue >= self.model.config.NURSE_BREAK_THRESHOLD:
            return self.create_break_task()

        pending_tasks = self.model.get_pending_tasks()
        if not pending_tasks:
            return None

        current_location_code = self.get_location_code(self.agent.pos)
        prob_dist = self.role_probabilities.get(current_location_code)
        
        if not prob_dist:
            # Default behavior: go to the oldest task if no specific rule exists
            oldest_step = min(task['creation_step'] for task in pending_tasks)
            oldest_tasks = [t for t in pending_tasks if t['creation_step'] == oldest_step]
            return self.agent.random.choice(oldest_tasks)

        destinations, probabilities = zip(*prob_dist)
        chosen_destination_type = self.agent.random.choices(destinations, weights=probabilities, k=1)[0]
        
        candidate_tasks = self.get_tasks_at_destination_type(chosen_destination_type, pending_tasks)

        if not candidate_tasks:
            # Fallback if no task exists at the probabilistically chosen destination
            oldest_step = min(task['creation_step'] for task in pending_tasks)
            oldest_tasks = [t for t in pending_tasks if t['creation_step'] == oldest_step]
            return self.agent.random.choice(oldest_tasks)
            
        return self.agent.random.choice(candidate_tasks)

    def get_location_code(self, pos):
        """ Converts a grid position (x, y) to a location code string. """
        if pos == self.model.nurse_station_location: return '1'
        if pos == self.model.treatment_room_location: return '2'
        if pos == self.model.staff_room_location: return '3'
        if pos in self.model.patient_room_locations: return 'patient_room'
        return 'unknown'

    def get_tasks_at_destination_type(self, dest_type, tasks):
        """ Finds all tasks that match the destination type. """
        if dest_type in ['patient_room', 'next_patient_room']:
            return [t for t in tasks if self.get_location_code(t['location']) == 'patient_room']
        
        # Convert location code back to a position on the grid
        target_pos_map = {
            '1': self.model.nurse_station_location,
            '2': self.model.treatment_room_location,
            '3': self.model.staff_room_location,
            '6': self.model.ward_entrance_location,
        }
        target_pos = target_pos_map.get(dest_type)
        
        if target_pos:
            return [t for t in tasks if t['location'] == target_pos]
        return []

    def create_break_task(self):
        """ Creates a pseudo-task for taking a break. """
        return {
            'id': 'BREAK',
            'type': 'Break',
            'location': self.model.staff_room_location,
            'is_break_task': True
        }

    def update_state(self):
        pass

print("Role-specific probabilistic decision logic loaded.")
