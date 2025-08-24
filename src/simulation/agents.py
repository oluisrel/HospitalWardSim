# src/simulation/agents.py

import mesa
import numpy as np
import heapq
import os

# --- Project-specific Imports ---
from logic.rule_based import RuleBasedDecisionMaker
from logic.fuzzy_logic import FuzzyLogicDecisionMaker
from logic.rl_policy import RLDecisionMaker
from logic.llm_agent import LLMDecisionMaker

# ============================================================================
# == A* Pathfinding Implementation
# ============================================================================

def heuristic(a, b):
    return abs(a[0] - b[0]) + abs(a[1] - b[1])

def a_star_search(model, start, goal):
    if start is None or goal is None: return []
    frontier = []
    heapq.heappush(frontier, (0, start))
    came_from = {start: None}
    cost_so_far = {start: 0}
    while frontier:
        _, current = heapq.heappop(frontier)
        if current == goal: break
        for next_node in model.grid.get_neighborhood(current, moore=True, include_center=False):
            if any(isinstance(agent, WallAgent) for agent in model.grid.get_cell_list_contents([next_node])):
                continue
            new_cost = cost_so_far[current] + 1
            if next_node not in cost_so_far or new_cost < cost_so_far[next_node]:
                cost_so_far[next_node] = new_cost
                priority = new_cost + heuristic(goal, next_node)
                heapq.heappush(frontier, (priority, next_node))
                came_from[next_node] = current
    path = []
    if goal in came_from:
        current = goal
        while current != start:
            path.append(current)
            if current not in came_from: return []
            current = came_from[current]
        path.reverse()
    return path

# ============================================================================
# == Base and Environment Agents
# ============================================================================

class WallAgent(mesa.Agent):
    def __init__(self, unique_id, model): super().__init__(unique_id, model)
    def step(self): pass

# ============================================================================
# == Core Simulation Agents
# ============================================================================

class NurseAgent(mesa.Agent):
    def __init__(self, unique_id, model, nurse_type):
        super().__init__(unique_id, model)
        self.nurse_type = nurse_type
        self.fatigue = 0.0
        self.current_task = None
        self.destination = None
        self.path = []
        self.distance_walked = 0
        self.state = "IDLE" 
        self.walking_speed = 1.0
        self.current_task_from_rl = None

        agent_logic = model.config.AGENT_LOGIC
        if agent_logic == 'Rule-Based':
            self.logic = RuleBasedDecisionMaker(self)
        elif agent_logic == 'Fuzzy-Logic':
            self.logic = FuzzyLogicDecisionMaker(self)
        elif agent_logic == 'RL-Policy':
            state_size = 4 
            action_size = 50 
            model_file_path = os.path.join('models', 'rl_policy', f"dqn_{model.config.LAYOUT.lower()}_weights.h5")
            self.logic = RLDecisionMaker(self, state_size, action_size, model_path=model_file_path)
        elif agent_logic == 'LLM-Powered':
            self.logic = LLMDecisionMaker(self)
        else:
            raise NotImplementedError(f"Agent logic '{agent_logic}' is not implemented.")

    def move(self):
        if self.path:
            steps_to_take = int(round(self.walking_speed))
            for _ in range(steps_to_take):
                if not self.path: break
                next_pos = self.path.pop(0)
                self.model.grid.move_agent(self, next_pos)
                self.fatigue = min(1.0, self.fatigue + self.model.config.NURSE_FATIGUE_RATE)
                self.distance_walked += 1

    def step(self):
        is_training_rl = hasattr(self, 'current_task_from_rl') and self.current_task_from_rl is not None

        if self.state == "IDLE":
            if is_training_rl:
                self.current_task = self.current_task_from_rl
                self.current_task_from_rl = None # Reset after using
            else:
                task_selection = self.logic.select_next_task()
                self.current_task = task_selection[0] if isinstance(task_selection, tuple) else task_selection

            if self.current_task:
                self.destination = self.current_task['location']
                self.path = a_star_search(self.model, self.pos, self.destination)
                self.state = "WORKING"

        elif self.state == "WORKING":
            if self.pos != self.destination:
                self.move()
            else: 
                if self.current_task.get('is_break_task', False):
                     self.fatigue = max(0.0, self.fatigue - (self.model.config.NURSE_FATIGUE_RATE * 10))
                     if self.fatigue <= 0.1:
                         self.state = "IDLE"
                         self.current_task = None
                else:
                    fatigue_increase = self.current_task.get('complexity', 0.1) * self.model.config.NURSE_FATIGUE_RATE
                    self.fatigue = min(1.0, self.fatigue + fatigue_increase)
                    
                    self.current_task['completion_step'] = self.model.schedule.steps
                    self.model.completed_tasks.append(self.current_task)
                    
                    if self.current_task.get("is_external"):
                        self.state = "EXTERNAL_TRIP"
                        self.destination = self.model.ward_entrance_location
                        self.path = a_star_search(self.model, self.pos, self.destination)
                    else:
                        self.state = "IDLE"

                    if self.current_task in self.model.tasks:
                        self.model.tasks.remove(self.current_task)
                    self.current_task = None

        elif self.state == "EXTERNAL_TRIP":
            if self.pos != self.destination:
                self.move()
            else: 
                self.state = "RETURNING"
                self.destination = self.model.nurse_station_location
                self.path = a_star_search(self.model, self.pos, self.destination)
        
        elif self.state == "RETURNING":
            if self.pos != self.destination:
                self.move()
            else: 
                self.state = "IDLE"

class PatientAgent(mesa.Agent):
    def __init__(self, unique_id, model, acuity):
        super().__init__(unique_id, model)
        self.acuity = acuity
    def step(self): pass
