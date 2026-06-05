"""
Replay a trained Diketo Q-learning agent step by step.

This file is designed for demonstrations: it shows the state, the action chosen
by the trained agent, the reward, and the new game status after each move.
"""

from environment import DiketoEnvironment
from train import load_trained_agent, train_agent, save_trained_agent


def get_outcome_label(reward, is_game_over):
    """
    Convert the reward and game status into a simple human-readable outcome.
    """
    if reward < 0:
        return "FAILED"

    if is_game_over == True:
        return "GAME WON"

    return "SUCCESS"


def replay_trained_agent(trained_agent, max_steps=200):
    """
    Run one game using the trained agent's greedy policy and print each step.
    """
    rules_profile = "standard"

    if hasattr(trained_agent, "rules_profile"):
        rules_profile = trained_agent.rules_profile

    game_environment = DiketoEnvironment(rules_profile=rules_profile)
    current_state = game_environment.reset()
    is_game_over = False
    step_number = 1
    total_reward = 0

    print("\n" + "=" * 80)
    print("TRAINED AGENT REPLAY")
    print("=" * 80)
    print(f"{'Step':<6}{'Round':<8}{'Stones':<9}{'Action':<14}{'Reward':<9}{'Score':<8}Outcome")
    print("-" * 80)

    while is_game_over == False and step_number <= max_steps:
        stones_before = current_state[0]
        round_before = current_state[1]

        # Greedy action uses the best learned Q-value and avoids random exploration.
        chosen_action = trained_agent.get_greedy_action(current_state)
        action_name = game_environment.get_action_name(chosen_action)

        next_state, reward, is_game_over = game_environment.step(chosen_action)
        total_reward = total_reward + reward
        outcome_label = get_outcome_label(reward, is_game_over)

        print(
            f"{step_number:<6}"
            f"{round_before:<8}"
            f"{stones_before:<9}"
            f"{action_name:<14}"
            f"{reward:<9}"
            f"{game_environment.get_current_score():<8}"
            f"{outcome_label}"
        )

        current_state = next_state
        step_number = step_number + 1

    print("-" * 80)
    print(f"Final score: {game_environment.get_current_score()}")
    print(f"Total replay reward: {total_reward}")
    print(f"States learned by agent: {trained_agent.get_number_of_states_learned()}")

    if game_environment.is_game_over == True and game_environment.current_round_number > game_environment.TOTAL_ROUNDS:
        print("Replay result: The trained agent completed all rounds.")
    elif game_environment.is_game_over == True:
        print("Replay result: The trained agent failed before completing all rounds.")
    else:
        print("Replay result: Replay stopped at the max step limit.")

    print("=" * 80)


def get_agent_for_replay():
    """
    Load an existing trained agent, or train a short fallback agent if needed.
    """
    try:
        trained_agent = load_trained_agent()
        print("Loaded trained_agent.pkl for replay.")
    except FileNotFoundError:
        print("trained_agent.pkl not found. Training a quick agent for replay...")
        trained_agent, rewards, scores, rounds, win_rates = train_agent(
            number_of_episodes=1000,
            show_progress=False,
        )
        save_trained_agent(trained_agent)

    return trained_agent


if __name__ == "__main__":
    agent_for_replay = get_agent_for_replay()
    replay_trained_agent(agent_for_replay)
