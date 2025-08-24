# src/logic/llm_agent.py

"""
Implements the LLM-based decision-making for nurse agents, as specified
for Phase 5 of the research plan. This version uses a live API call to a
generative AI model.
"""

import json
import os
import google.generativeai as genai
import time # --- ADDITION: Import the time library for the cooldown ---

class LLMDecisionMaker:
    """
    A decision-making model that uses a Large Language Model to select tasks
    by generating a JSON-formatted response based on a detailed prompt.
    """

    def __init__(self, agent):
        self.agent = agent
        self.model = agent.model
        # --- Configure the Gemini API ---
        self.llm = genai.GenerativeModel('gemini-2.5-flash-preview-05-20')

    def _format_prompt(self, pending_tasks):
        """
        Formats the current simulation state into a detailed prompt for the LLM.
        """
        agent_profile = {
            "role": self.agent.nurse_type,
            "fatigue_level": f"{self.agent.fatigue:.2f}",
            "current_location": self.agent.pos,
            "current_task": self.agent.current_task['id'] if self.agent.current_task else "None"
        }

        ward_status = {
            "pending_tasks_count": len(pending_tasks),
            "tasks": [
                {
                    "id": task['id'],
                    "type": task['type'],
                    "patient_acuity": task['urgency'],
                    "location": task['location']
                } for task in pending_tasks[:10]
            ]
        }
        
        crisis_event = self.model.crisis_event or "No crisis."

        prompt = f"""
        You are a {self.agent.nurse_type} in a hospital ward simulation.
        Your current status is: {json.dumps(agent_profile, indent=2)}

        The overall ward status is: {json.dumps(ward_status, indent=2)}

        Current Crisis Event: {crisis_event}

        Your goal is to choose the most critical and logical next action.
        Consider patient acuity, task type, and your fatigue.
        
        Choose one action from the list of pending tasks by its ID, or choose 'Take a Break'.
        
        Output your decision as a single, raw JSON object with "action_id" and "rationale" keys ONLY. Do not wrap it in markdown.
        Example: {{"action_id": "T123", "rationale": "Patient is critical and nearby."}}
        Example: {{"action_id": "Take a Break", "rationale": "My fatigue is high and there are no urgent tasks."}}
        """
        return prompt

    def select_next_task(self):
        """
        Generates a prompt, sends it to the LLM, and parses the response.
        """
        pending_tasks = self.model.get_pending_tasks()
        if not pending_tasks and self.agent.fatigue < 0.8:
            return None

        prompt = self._format_prompt(pending_tasks)
        
        try:
            print("--- LLMDecisionMaker: Calling Gemini API... ---")
            response = self.llm.generate_content(prompt)
            
            # --- ADDITION: Add a 1-second cooldown to respect API rate limits ---
            time.sleep(1)

            response_text = response.text.strip()
            
            if response_text.startswith("```json"):
                response_text = response_text[7:-4]

            decision = json.loads(response_text)
            action_id = decision.get("action_id")
            
            print(f"--- LLM Response Received: Action = {action_id} ---")

            if action_id == "Take a Break":
                return self.create_break_task()
            
            chosen_task = next((t for t in pending_tasks if t['id'] == action_id), None)
            return chosen_task

        except Exception as e:
            print(f"--- LLM ERROR: {e}. Falling back to simple logic. ---")
            if self.agent.fatigue > 0.8:
                return self.create_break_task()
            return min(pending_tasks, key=lambda t: t['creation_step']) if pending_tasks else None


    def create_break_task(self):
        """Creates a pseudo-task for taking a break."""
        return {
            'id': 'BREAK', 'type': 'Break',
            'location': self.model.staff_room_location, 'is_break_task': True
        }
