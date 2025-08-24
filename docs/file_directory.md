This directory structure organizes the research project into distinct folders for documentation, data, source code, analysis notebooks, and results, following best practices for a scientific computing project.C:\Users\YourUser\Documents\Projects\HospitalWardSim\
│
├── .gitignore             # Specifies intentionally untracked files to ignore.
├── README.md              # High-level overview of the project, setup, and how to run it.
├── requirements.txt       # Lists Python packages required for the project (e.g., mesa, tensorflow, openai).
│
├── docs\                  # For all documentation and literature.
│   ├── research_framework.md
│   ├── research_plan.md
│   └── literature\
│       ├── Nazarian_Thesis.pdf
│       ├── Nazarian_Conf1.pdf
│       └── Nazarian_Conf2.pdf
│
├── data\                  # For all simulation data.
│   ├── raw\               # Original, immutable data.
│   │   └── thesis_data.csv  # Extracted journey frequencies, distances from thesis.
│   └── processed\         # Cleaned and pre-processed data for the simulation.
│       └── calibration_data.csv
│
├── src\                   # Main source code for the simulation.
│   ├── main.py            # Main script to run experiments and phases.
│   ├── config.py          # Central configuration for all parameters.
│   │
│   ├── simulation\        # Core Agent-Based Model components.
│   │   ├── environments.py  # Defines the ward layouts (Corridor, Radial, etc.).
│   │   ├── agents.py        # Defines the classes for all agent types (Nurse, Patient, etc.).
│   │   └── model.py         # The main ABM model class that orchestrates the simulation steps.
│   │
│   ├── logic\             # For the different agent decision-making models.
│   │   ├── rule_based.py    # Logic for Phase 1 & 2 agents.
│   │   ├── rl_policy.py     # Code for training and running the RL agent (Phase 3).
│   │   └── llm_agent.py     # Code for the LLM agent integration (Phase 4).
│   │
│   └── utils\             # Helper scripts and utility functions.
│       ├── data_logger.py   # Handles logging of simulation output.
│       └── visualizations.py# Functions to generate plots and heatmaps.
│
├── notebooks\             # Jupyter notebooks for analysis and exploration.
│   ├── 1_Exploratory_Data_Analysis.ipynb
│   ├── 2_Phase1_Baseline_Analysis.ipynb
│   ├── 3_Phase2_Stress_Test_Analysis.ipynb
│   ├── 4_Phase3_RL_Analysis.ipynb
│   ├── 5_Phase4_LLM_Analysis.ipynb
│   └── 6_Phase5_Sensitivity_Analysis.ipynb
│
└── results\               # For storing the output of the simulation runs.
    ├── phase_1_baseline\
    │   ├── logs\          # Raw, detailed simulation output logs.
    │   ├── tables\        # Summary tables in .csv format.
    │   ├── plots\         # Generated plots in .svg format.
    │   └── reports\       # Combined PDF reports of tables and plots.
    ├── phase_2_stress_test\
    │   ├── logs\
    │   ├── tables\
    │   ├── plots\
    │   └── reports\
    ├── phase_3_rl_efficacy\
    │   ├── logs\
    │   ├── tables\
    │   ├── plots\
    │   └── reports\
    ├── phase_4_llm_crisis\
    │   ├── logs\
    │   ├── communication_transcripts\
    │   ├── tables\
    │   ├── plots\
    │   └── reports\
    └── phase_5_sensitivity\
        ├── logs\
        ├── tables\
        ├── plots\
        └── reports\
