# src/logic/rule_based.py

"""
Implements the rule-based decision-making logic for nurse agents.
This logic is used in Phase 1 (Baseline) and Phase 2 (High-Stress).
"""

import numpy as np

class RuleBasedDecisionMaker:
    """
    A simple decision-making model where agents follow a fixed set of rules.
    """

    def __init__(self, agent):
        """
        Initializes the decision maker.
        
        Args:
            agent: The nurse agent this decision maker is attached to.
        """
        self.agent = agent
        self.model = agent.model

    def select_next_task(self):
        """
        Selects the next task using a hybrid "oldest-first, then closest" logic.

        The rule is:
        1. If fatigue is high, take a break.
        2. Find all tasks that have been waiting the longest (oldest creation_step).
        3. From that subset of oldest tasks, find the one closest to the agent.
        """
        # Rule 1: Check if a break is needed
        if self.agent.fatigue >= self.model.config.NURSE_BREAK_THRESHOLD:
            return self.create_break_task()

        pending_tasks = self.model.get_pending_tasks()
        if not pending_tasks:
            return None

        # Rule 2: Find the oldest task(s)
        # Find the minimum creation_step among all pending tasks
        oldest_step = min(task['creation_step'] for task in pending_tasks)
        
        # Filter to get a list of all tasks created at that oldest step
        oldest_tasks = [t for t in pending_tasks if t['creation_step'] == oldest_step]

        # Rule 3: Find the closest among the oldest tasks
        my_location = self.agent.pos
        
        distances = [
            np.linalg.norm(np.array(my_location) - np.array(task['location']))
            for task in oldest_tasks
        ]

        closest_task_index = np.argmin(distances)
        
        return oldest_tasks[closest_task_index]

    def create_break_task(self):
        """ Creates a pseudo-task for taking a break. """
        return {
            'id': 'BREAK',
            'type': 'Break',
            'location': self.model.staff_room_location,
            'is_break_task': True
        }

    def update_state(self):
        """ Placeholder for more advanced logic modules. """
        pass

print("Rule-Based decision logic loaded.")
