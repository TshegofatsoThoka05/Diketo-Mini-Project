# Model Limitations and Rule Abstractions

This project is a simplified reinforcement learning model of Diketo. It is designed to demonstrate AI decision-making, not to perfectly reproduce every physical and cultural detail of the traditional game.

## Rules Included

- The game uses 10 stones per round.
- The agent aims to progress through 10 rounds.
- The player chooses between safe, risky, and multi-pick actions.
- Each action has a different success probability.
- Successful safe actions collect stones and increase score.
- Successful risky and multi-pick actions collect more stones but receive negative reward to discourage picking too many stones at once.
- Failed actions represent dropping the ghoen and end the current attempt.
- The Q-learning agent learns from reward and penalty feedback.

## Rules Abstracted

- Throwing and catching the ghoen is represented by success probability.
- Physical hand speed and timing are not directly simulated.
- Local rule variations are not separately implemented.
- Multiplayer mode compares separate attempts by score.
- The GUI demonstrates gameplay visually but does not simulate real hand movement.

## Why This Is Acceptable for RL

Reinforcement learning needs clear states, actions, and rewards. The simplified model converts Diketo into:

- State: stones remaining, current round, score bucket
- Action: safe pick, risky pick, multi pick
- Reward: points for success, penalties for failure, bonuses for round/game completion

This makes the game suitable for Q-learning while preserving the central decision: choosing between safer rewarded actions and faster but penalised risky actions.

## Critical Evaluation of the Reward Function

The reward function is a useful starting point, but it is not sufficient if it only rewards final victory and penalises failure. Diketo can require many actions before the agent either wins or drops the ghoen, so a reward signal that only appears at the end would be sparse. The agent would struggle to know which earlier choices helped or harmed its progress.

The current project therefore uses reward shaping. A safe pick gives positive reward because it follows the intended one-stone strategy. Risky and multi-pick actions can collect more stones, but they receive negative reward because the model is teaching the agent not to pick two or more stones at once. Dropping the ghoen also gives a negative penalty and ends the attempt.

Two improvements are useful:

- Intermediate progress rewards: give a bonus when a round is completed.
  Justification: this helps the agent connect a sequence of safe moves with longer-term progress instead of learning only from the final game outcome.
- Risk-control penalties: give negative reward for risky and multi-pick actions, and a stronger penalty when the ghoen is dropped.
  Justification: this teaches the agent that collecting stones quickly is not always desirable; it should learn the safer strategy that matches the intended rule abstraction.

## Win-Focused Optimisation

The standard rules are intentionally difficult: even a 90% safe-pick success rate gives a low chance of completing 10 stones across 10 rounds without any failure.

To demonstrate reinforcement learning more clearly, the project also includes a `win_focused` rule profile. This profile keeps the same state/action structure but makes survival more learnable by:

- increasing safe-pick reliability,
- using stronger penalties for risky failure,
- increasing round-completion and game-win bonuses,
- lowering the final exploration rate so the trained agent behaves more consistently.

This is not meant to replace the original model. It is a training profile used to show how reward shaping can guide an agent toward long-term success.

## Suggested Report Wording

This project models Diketo as a reinforcement learning environment. The physical skill of throwing and catching the ghoen is abstracted into action success probabilities. This allows the agent to learn strategic risk-reward decisions while keeping the environment simple enough for tabular Q-learning.
