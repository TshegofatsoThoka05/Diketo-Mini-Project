"""
Training script for Diketo Q-learning agent
Runs multiple episodes and tracks performance improvement over time
"""

import pickle
from environment import DiketoEnvironment
from Q_learning import QLearningAgent


def calculate_average(values):
    """
    Calculate an average with an explicit loop for readability.

    Returning 0.0 for an empty list prevents division-by-zero errors in
    short training runs or tests.
    """
    if len(values) == 0:
        return 0.0

    total = 0
    for value in values:
        total = total + value

    return total / len(values)


def calculate_win_rate(recent_wins):
    """
    Calculate the rolling win-rate percentage from 0/1 win markers.
    """
    if len(recent_wins) == 0:
        return 0.0

    wins_sum = 0
    for win_value in recent_wins:
        wins_sum = wins_sum + win_value

    return (wins_sum / len(recent_wins)) * 100


def calculate_milestone_rates(episode_rounds, milestone_round=1, window_size=100):
    """
    Calculate rolling completion rates for a smaller progress milestone.

    A full 10-round win is very difficult in this environment, so tracking
    whether the agent completes at least one round gives a clearer progress view.
    """
    milestone_rates = []

    for current_index in range(len(episode_rounds)):
        window_start = current_index - window_size + 1

        if window_start < 0:
            window_start = 0

        window_rounds = episode_rounds[window_start:current_index + 1]
        milestone_hits = []

        for rounds_completed in window_rounds:
            if rounds_completed >= milestone_round:
                milestone_hits.append(1)
            else:
                milestone_hits.append(0)

        milestone_rates.append(calculate_win_rate(milestone_hits))

    return milestone_rates


def clamp_rounds_completed(round_number, total_rounds):
    """
    Keep the reported round count inside the valid range for presentation.
    """
    rounds_completed = round_number - 1

    if rounds_completed < 0:
        rounds_completed = 0

    return rounds_completed


def train_agent(number_of_episodes=5000, show_progress=True, rules_profile="win_focused"):
    """
    Train Q-learning agent on Diketo environment.
    
    Args:
        number_of_episodes: How many games to play for training
        show_progress: Whether to print progress every 500 episodes
    
    Returns:
        trained_agent: The QLearningAgent after training
        episode_rewards: List of total rewards for each episode
        episode_scores: List of final scores for each episode
        episode_rounds: List of rounds completed for each episode
        win_rates: List of rolling win rates (last 100 episodes)
    """
    # Create the environment using the selected rule profile.
    game_environment = DiketoEnvironment(rules_profile=rules_profile)

    # Win-focused training should explore, but it should settle on safe choices quickly.
    if rules_profile == "win_focused":
        learning_agent = QLearningAgent(
            learning_rate=0.15,
            discount_factor=0.98,
            exploration_rate=1.0,
            exploration_decay=0.992,
            minimum_exploration=0.001,
        )
    else:
        learning_agent = QLearningAgent()

    # Store the rule profile on the agent so evaluation, replay, and GUI demos
    # can create matching environments later.
    learning_agent.rules_profile = rules_profile
    
    # Lists to store training metrics
    episode_rewards = []
    episode_scores = []
    episode_rounds = []
    win_rates = []
    
    # Track wins over last 100 episodes
    recent_wins = []
    
    # Main training loop
    for episode_index in range(number_of_episodes):
        # Run one complete episode using the agent's built-in method
        total_reward, final_score = learning_agent.run_one_episode(game_environment)
        
        # Store metrics
        episode_rewards.append(total_reward)
        episode_scores.append(final_score)
        
        # Convert the environment's current round into a completed-round count.
        game_stats = game_environment.get_game_statistics()
        rounds_completed = clamp_rounds_completed(
            game_stats["round"],
            game_environment.TOTAL_ROUNDS,
        )
        episode_rounds.append(rounds_completed)
        
        # Track win rate (win = completed all 10 rounds)
        if rounds_completed >= game_environment.TOTAL_ROUNDS:
            recent_wins.append(1)
        else:
            recent_wins.append(0)
        
        # Keep only last 100 episodes for rolling win rate
        if len(recent_wins) > 100:
            recent_wins.pop(0)
        
        # Calculate current win rate percentage from the rolling 100-game window.
        current_win_rate = calculate_win_rate(recent_wins)
        win_rates.append(current_win_rate)
        
        # Print progress every 500 episodes
        if show_progress:
            is_progress_episode = ((episode_index + 1) % 500 == 0)
            
            if is_progress_episode:
                # Calculate average metrics over last 100 episodes
                if len(episode_scores) >= 100:
                    recent_scores = episode_scores[-100:]
                    recent_rounds = episode_rounds[-100:]
                    
                    average_score = calculate_average(recent_scores)
                    average_round = calculate_average(recent_rounds)
                else:
                    average_score = calculate_average(episode_scores)
                    average_round = calculate_average(episode_rounds)
                
                print(f"Episode {episode_index + 1}/{number_of_episodes} | "
                      f"Average Score: {average_score:.1f} | "
                      f"Average Round: {average_round:.1f} | "
                      f"Win Rate: {current_win_rate:.1f}% | "
                      f"Exploration Rate: {learning_agent.exploration_rate:.3f} | "
                      f"States Learned: {learning_agent.get_number_of_states_learned()}")
    
    # Print training summary
    print("\n" + "=" * 50)
    print("TRAINING COMPLETE")
    print("=" * 50)
    
    if len(win_rates) > 0:
        print(f"Final win rate: {win_rates[-1]:.1f}%")
    else:
        print("Final win rate: 0.0%")
    
    if len(episode_scores) >= 500:
        final_scores = episode_scores[-500:]
        final_average_score = calculate_average(final_scores)
        print(f"Final average score (last 500 episodes): {final_average_score:.2f}")
    
    print(f"Total states learned: {learning_agent.get_number_of_states_learned()}")
    print("=" * 50)
    
    return learning_agent, episode_rewards, episode_scores, episode_rounds, win_rates


def save_training_metrics(
    episode_rewards,
    episode_scores,
    episode_rounds,
    win_rates,
    filename="training_metrics.pkl",
    rules_profile="win_focused",
):
    """
    Save training metrics to a file for later use.
    """
    metrics_to_save = {
        "rewards": episode_rewards,
        "scores": episode_scores,
        "rounds": episode_rounds,
        "win_rates": win_rates,
        "round_one_rates": calculate_milestone_rates(episode_rounds, milestone_round=1),
        "rules_profile": rules_profile,
    }
    
    with open(filename, 'wb') as file_handle:
        pickle.dump(metrics_to_save, file_handle)
    
    print(f"\nTraining metrics saved to {filename}")


def save_training_metrics_csv(episode_rewards, episode_scores, episode_rounds, win_rates, filename="training_metrics.csv"):
    """
    Save training metrics as CSV so the results can be opened in Excel.
    """
    round_one_rates = calculate_milestone_rates(episode_rounds, milestone_round=1)

    with open(filename, "w") as file_handle:
        file_handle.write("episode,reward,score,rounds_completed,win_rate,round_one_rate\n")

        for index in range(len(episode_rewards)):
            episode_number = index + 1
            file_handle.write(
                f"{episode_number},"
                f"{episode_rewards[index]:.4f},"
                f"{episode_scores[index]},"
                f"{episode_rounds[index]},"
                f"{win_rates[index]:.2f},"
                f"{round_one_rates[index]:.2f}\n"
            )

    print(f"Training metrics CSV saved to {filename}")


def save_trained_agent(trained_agent, filename="trained_agent.pkl", rules_profile="win_focused"):
    """
    Save the trained Q-table and hyperparameters for replay or later evaluation.
    """
    agent_data = {
        "q_table": trained_agent.export_q_table(),
        "learning_rate": trained_agent.learning_rate,
        "discount_factor": trained_agent.discount_factor,
        "exploration_rate": trained_agent.exploration_rate,
        "exploration_decay": trained_agent.exploration_decay,
        "minimum_exploration": trained_agent.minimum_exploration,
        "rules_profile": rules_profile,
    }

    with open(filename, "wb") as file_handle:
        pickle.dump(agent_data, file_handle)

    print(f"Trained agent saved to {filename}")


def load_trained_agent(filename="trained_agent.pkl"):
    """
    Load a previously saved Q-learning agent.
    """
    with open(filename, "rb") as file_handle:
        agent_data = pickle.load(file_handle)

    loaded_agent = QLearningAgent(
        learning_rate=agent_data["learning_rate"],
        discount_factor=agent_data["discount_factor"],
        exploration_rate=agent_data["exploration_rate"],
        exploration_decay=agent_data["exploration_decay"],
        minimum_exploration=agent_data["minimum_exploration"],
    )

    # Restore the learned Q-values after rebuilding the agent object.
    loaded_agent.import_q_table(agent_data["q_table"])
    loaded_agent.rules_profile = agent_data.get("rules_profile", "standard")
    return loaded_agent


# Main execution
if __name__ == "__main__":
    print("=== Starting Diketo Agent Training ===\n")
    
    # Train the agent
    rules_profile = "win_focused"
    trained_agent, rewards, scores, rounds, win_rates = train_agent(
        number_of_episodes=5000,
        show_progress=True,
        rules_profile=rules_profile,
    )
    
    # Save metrics for graph generation
    save_training_metrics(rewards, scores, rounds, win_rates, rules_profile=rules_profile)
    save_training_metrics_csv(rewards, scores, rounds, win_rates)

    # Save the trained agent so replay.py can demonstrate its learned choices.
    save_trained_agent(trained_agent, rules_profile=rules_profile)
    
    # Display sample of learned Q-table
    trained_agent.display_q_table(top_n=5)
    
    print("\nTraining complete! Run evaluate.py to see performance graphs.")
