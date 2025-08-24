# Hospital Ward Simulation Project

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

This repository contains the source code for the agent-based simulation study investigating the relationship between hospital ward layouts and the performance of intelligent agents, based on the foundational research by Nazarian (2013). The model was used to generate the findings for the manuscript "Agent-Based Modelling of the Interplay of Hospital Ward Layout, Operational Stress, and Agent Logic".

## Project Structure

```
HospitalWardSim/
├── data/              # Raw and processed data (excluded by .gitignore)
├── docs/              # Research framework, plan, and literature
├── models/            # Saved model weights (excluded by .gitignore)
├── notebooks/         # Jupyter notebooks for analysis of each phase
├── results/           # Simulation outputs (excluded by .gitignore)
├── src/
│   ├── analysis.py    # Script to analyze simulation results
│   ├── config.py      # Central configuration for experiments
│   ├── main.py        # Main script to run simulations
│   └── logic/         # Agent decision-making modules
│   └── simulation/    # Core ABM classes (agents, model)
├── requirements.txt   # Project dependencies
├── train_rl_agent.py  # Script for training the RL agent (Phase 4)
└── README.md
```

## Installation

This simulation is built in Python. To create the virtual environment and install the necessary dependencies, navigate to the project's root directory and run:

```bash
# Create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate  # On Windows use `.venv\Scripts\activate`

# Install dependencies
pip install -r requirements.txt
```

## Usage

### Running the Simulation

To run a Monte Carlo simulation for a specific phase, first set the desired parameters in `src/config.py` (e.g., `CURRENT_PHASE`, `AGENT_LOGIC`), and then execute:

```bash
python src/main.py --runs 20 --steps 480
```

### Analyzing the Results

To generate the summary tables, plots, and PDF reports from a simulation run, use the analysis script:

```bash
python src/analysis.py path/to/your/results_folder
```

## Citation

If you use this code in your research, please cite the original paper:

> [Your Full APA/MLA Citation Here Once Published]