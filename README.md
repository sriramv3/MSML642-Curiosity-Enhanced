# Curiosity-Driven Reinforcement Learning for Robotic Exploration

Adharsh Maheswaran and Sriram Vema

This project compares frontier-based exploration, standard Proximal Policy Optimization (PPO), and PPO with an Intrinsic Curiosity Module (ICM). Each agent explores the same held-out grid maps with a goal of discovering 95% of the reachable free cells within 500 steps.

## Set up

Create a virtual environment and install the versions

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m unittest
```

## Start the simulation demo

From the repository root, run this command after installing the dependencies.

```powershell
.\.venv\Scripts\python.exe exploration_simulation.py
```

The demo uses a random-movement agent and opens a Matplotlib window showing the true map and the robot's discovered map side by side. Use `--seed` to choose a map or `--max-steps` to set how long the robot explores.


## Reproduce the full experiment

Run both commands in order.

```powershell
.\.venv\Scripts\python.exe exploration_experiment.py train --output models/report_rerun
.\.venv\Scripts\python.exe exploration_experiment.py evaluate --output models/report_rerun
```


## Evaluate the saved checkpoints

Use this shortcut to regenerate the tuning and test results without retraining.

```powershell
New-Item -ItemType Directory -Force models/saved_checkpoint_eval | Out-Null
Copy-Item models/experiment/ppo_*.zip models/saved_checkpoint_eval
.\.venv\Scripts\python.exe exploration_experiment.py evaluate --output models/saved_checkpoint_eval
```

