# Diketo Q-Learning Mini Project

This project demonstrates a simplified reinforcement learning version of Diketo, a traditional Southern African stone game. The agent uses tabular Q-learning to learn which action gives the best reward in different game states.

## Main Features

- Diketo environment with stones, rounds, score, rewards, and failure penalties.
- Q-learning agent with exploration, exploitation, and Q-table updates.
- Training metrics saved as both `.pkl` and `.csv` files.
- Evaluation charts showing learning progress and milestone completion.
- Text summary for assignment reporting.
- Step-by-step replay of a trained agent.
- Visual GUI demo with Solo, Human vs AI, and AI vs AI modes.

## How To Run

Use `py` in PowerShell from this project folder.

```powershell
py main.py
py train.py
py evaluate.py
py replay.py
py pyqt_demo.py
```

## Output Files

- `trained_agent.pkl`: saved Q-table and hyperparameters for replay and GUI AI moves.
- `training_metrics.pkl`: saved Python metrics for evaluation.
- `training_metrics.csv`: spreadsheet-friendly training results.
- `diketo_learning_curves.png`: chart image for the report.
- `evaluation_summary.txt`: concise report-ready evaluation summary.

## Simplified Model

The real game of Diketo involves physical timing, throwing and catching the ghoen, hand movement, and local rule variations. This project abstracts those physical skills into success probabilities:

- `safe_pick`: high success, positive reward
- `risky_pick`: medium success, negative reward
- `multi_pick`: lower success, stronger negative reward

This keeps the project suitable for reinforcement learning while still representing the risk-reward decisions in the game.

## Suggested Demo Order

1. Run `py train.py` to train and save the agent.
2. Run `py evaluate.py` and show `diketo_learning_curves.png`.
3. Open `evaluation_summary.txt` and discuss the score improvement.
4. Run `py replay.py` to show the trained policy in text form.
5. Run `py pyqt_demo.py` to demonstrate manual play, Human vs AI, and AI vs AI.
