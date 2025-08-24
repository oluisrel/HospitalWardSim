# src/simulation/model.py

import mesa
from .agents import NurseAgent, PatientAgent, WallAgent
from .environments import LAYOUTS

# --- DataCollector Functions ---

def get_nurse_fatigue(agent):
    if isinstance(agent, NurseAgent): return agent.fatigue
    return None

def compute_open_tasks(model):
    return len(model.tasks)

def compute_total_distance_walked(model):
    total_distance_cells = sum(agent.distance_walked for agent in model.schedule.agents if isinstance(agent, NurseAgent))
    return total_distance_cells * model.config.GRID_CELL_TO_METER_SCALE

def get_nurse_positions(model):
    """ Returns a list of (x, y) positions for all nurse agents. """
    return [agent.pos for agent in model.schedule.agents if isinstance(agent, NurseAgent)]


class WardModel(mesa.Model):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.schedule = mesa.time.RandomActivation(self)
        self.tasks = []
        self.task_id_counter = 0
        self.completed_tasks = []
        self.crisis_event = None 
        
        layout_map = LAYOUTS.get(self.config.LAYOUT)
        if not layout_map: raise ValueError(f"Layout '{self.config.LAYOUT}' not found.")
            
        self.height = len(layout_map)
        self.width = max(len(line) for line in layout_map)
        self.grid = mesa.space.MultiGrid(self.width, self.height, torus=False)
        
        self.patient_room_locations = []
        self.staff_room_location = None
        self.treatment_room_location = None
        self.ward_entrance_location = None
        self.nurse_station_location = None
        self.supply_closet_location = None

        agent_id_counter = 0
        for y, line in enumerate(layout_map):
            for x, cell_content in enumerate(line):
                pos = (x, self.height - 1 - y)
                if cell_content == '#':
                    agent = WallAgent(agent_id_counter, self)
                    self.grid.place_agent(agent, pos)
                    agent_id_counter += 1
                elif cell_content == 'P': self.patient_room_locations.append(pos)
                elif cell_content == 'S': self.staff_room_location = pos
                elif cell_content == 'T': self.treatment_room_location = pos
                elif cell_content == 'E': self.ward_entrance_location = pos
                elif cell_content == 'N': self.nurse_station_location = pos
                elif cell_content == 'C': self.supply_closet_location = pos

        self.patient_agents = self._create_patient_agents()
        self._create_staff_agents()
        self._create_daily_workload()

        self.datacollector = mesa.DataCollector(
            model_reporters={
                "OpenTasks": compute_open_tasks, 
                "TotalDistanceWalked": compute_total_distance_walked,
                "NursePositions": get_nurse_positions
            },
            agent_reporters={"Fatigue": get_nurse_fatigue}
        )

    def _create_daily_workload(self):
        """ Creates a fixed list of tasks for the entire shift. """
        for _ in range(self.config.TOTAL_DAILY_TASKS):
            # --- ADDITION for Phase 6 ---
            # Check if this task should be a supply run
            if self.random.random() < self.config.SUPPLY_RUN_PROBABILITY:
                new_task = {
                    "id": f"T{self.task_id_counter}", "type": "Supply Run",
                    "patient_id": None, "location": self.supply_closet_location,
                    "urgency": "stable", "complexity": 0.1,
                    "duration": 1, "creation_step": self.schedule.steps,
                    "is_external": False # It's an internal trip
                }
            else: # Create a normal patient task
                if not self.patient_agents: continue
                patient = self.random.choice(self.patient_agents)
                
                # Exclude 'Supply Run' from random patient tasks
                patient_task_types = {k: v for k, v in self.config.TASK_TYPES.items() if k != 'Supply Run'}
                task_type_name = self.random.choice(list(patient_task_types.keys()))
                
                props = self.config.TASK_TYPES[task_type_name]
                is_external = self.random.random() < self.config.EXTERNAL_TASK_PROBABILITY
                new_task = {
                    "id": f"T{self.task_id_counter}", "type": task_type_name,
                    "patient_id": patient.unique_id, "location": patient.pos,
                    "urgency": patient.acuity, "complexity": props.get('complexity', 0.5),
                    "duration": 1, "creation_step": self.schedule.steps,
                    "is_external": is_external
                }
            
            self.tasks.append(new_task)
            self.task_id_counter += 1

    def _create_patient_agents(self):
        num_rooms = len(self.patient_room_locations)
        acuity_mix = self.config.PATIENT_ACUITY_MIX[self.config.ACTIVE_ACUITY_MIX]
        patient_id = sum(1 for agent in self.schedule.agents if isinstance(agent, WallAgent))
        created_patients = []
        acuity_list = []
        for acuity, percentage in acuity_mix.items():
            count = int(round(num_rooms * percentage))
            acuity_list.extend([acuity] * count)
        
        while len(acuity_list) < num_rooms:
            acuity_list.append('stable')
        acuity_list = acuity_list[:num_rooms]

        self.random.shuffle(acuity_list)
        for i, room_pos in enumerate(self.patient_room_locations):
            acuity = acuity_list[i]
            patient = PatientAgent(patient_id, self, acuity)
            self.grid.place_agent(patient, room_pos)
            self.schedule.add(patient)
            created_patients.append(patient)
            patient_id += 1
        return created_patients

    def _create_staff_agents(self):
        staffing = self.config.STAFFING_LEVELS[self.config.SHIFT]
        agent_id = len(self.schedule.agents) + len(self.patient_agents)
        for nurse_type, count in staffing.items():
            for _ in range(count):
                nurse = NurseAgent(agent_id, self, nurse_type)
                start_pos = self.nurse_station_location or self.staff_room_location
                if start_pos: self.grid.place_agent(nurse, start_pos)
                self.schedule.add(nurse)
                agent_id += 1

    def get_pending_tasks(self):
        return self.tasks

    def calculate_reward(self, agent, action_index):
        reward = 0
        reward -= 0.1 

        if agent.fatigue > 0.8:
            reward -= 5.0

        pending_tasks = self.get_pending_tasks()
        
        if action_index < len(pending_tasks):
            task = pending_tasks[action_index]
            if task['urgency'] == 'critical': reward += 100
            elif task['urgency'] == 'watch': reward += 20
            else: reward += 5
        elif action_index == len(pending_tasks):
            if agent.fatigue > 0.8: reward += 10
            else: reward -= 10
        else:
            if not pending_tasks: reward += 1
            else: reward -= 2
                
        return reward

    def step(self):
        self.datacollector.collect(self)
        self.schedule.step()
