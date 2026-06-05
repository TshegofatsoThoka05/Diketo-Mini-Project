"""
Evaluation script for Diketo Q-learning agent
Generates learning curves and compares against random baseline
"""

import pickle
import random
import matplotlib.pyplot as plt
from environment import DiketoEnvironment
from train import load_trained_agent, train_agent


def calculate_average(values):
    """
    Calculate an average using a loop so the arithmetic stays easy to follow.
    """
    if len(values) == 0:
        return 0.0

    total = 0
    for value in values:
        total = total + value

    return total / len(values)


def load_training_metrics(filename="training_metrics.pkl"):
    """
    Load training metrics from a pickle file.
    """
    try:
        with open(filename, 'rb') as file_handle:
            metrics = pickle.load(file_handle)
        return metrics
    except FileNotFoundError:
        print(f"Error: {filename} not found. Run train.py first.")
        return None


def calculate_moving_average(data_list, window_size=100):
    """
    Calculate moving average of a list using a loop.
    """
    moving_averages = []
    
    for index in range(len(data_list) - window_size + 1):
        window_sum = 0
        for offset in range(window_size):
            window_sum = window_sum + data_list[index + offset]
        window_average = window_sum / window_size
        moving_averages.append(window_average)
    
    return moving_averages


def calculate_milestone_rates(episode_rounds, milestone_round=1, window_size=100):
    """
    Calculate rolling completion rates for a smaller milestone than full victory.

    Full 10-round wins can stay at 0% for a long time, so this helps the chart
    show whether the agent is at least learning to complete early rounds.
    """
    milestone_rates = []

    for current_index in range(len(episode_rounds)):
        window_start = current_index - window_size + 1

        if window_start < 0:
            window_start = 0

        window_rounds = episode_rounds[window_start:current_index + 1]
        success_count = 0

        for rounds_completed in window_rounds:
            if rounds_completed >= milestone_round:
                success_count = success_count + 1

        milestone_rate = (success_count / len(window_rounds)) * 100
        milestone_rates.append(milestone_rate)

    return milestone_rates


def find_largest_value(values):
    """
    Find the largest value in a list using a loop.
    """
    if len(values) == 0:
        return 0

    largest_value = values[0]

    for value in values:
        if value > largest_value:
            largest_value = value

    return largest_value


def analyze_learned_policy(trained_agent):
    """
    Count which action the trained agent prefers across learned states.
    """
    action_counts = {
        "safe_pick": 0,
        "risky_pick": 0,
        "multi_pick": 0,
    }

    for game_state in trained_agent.q_table.keys():
        best_action = trained_agent.get_greedy_action(game_state)
        best_action_name = trained_agent.ACTION_NAMES[best_action]
        action_counts[best_action_name] = action_counts[best_action_name] + 1

    return action_counts


def find_most_common_action(action_counts):
    """
    Return the action name that appears most often in a count dictionary.
    """
    most_common_action = "none"
    highest_count = -1

    for action_name, action_count in action_counts.items():
        if action_count > highest_count:
            highest_count = action_count
            most_common_action = action_name

    return most_common_action, highest_count


def get_agent_rules_profile(trained_agent):
    """
    Read the rule profile saved with the trained agent.
    """
    if hasattr(trained_agent, "rules_profile"):
        return trained_agent.rules_profile

    return "standard"


def run_random_game(game_environment):
    """
    Play one complete game using random actions as a baseline strategy.
    """
    game_environment.reset()
    is_game_over = False

    while is_game_over == False:
        random_action = random.randint(0, 2)
        next_state, action_reward, is_game_over = game_environment.step(random_action)

    return game_environment.get_current_score()


def run_greedy_agent_game(game_environment, trained_agent):
    """
    Play one complete game using the agent's best learned action each step.

    Evaluation should not use exploration, otherwise the trained agent is still
    partly random and the comparison becomes less reliable.
    """
    game_environment.reset()
    is_game_over = False

    while is_game_over == False:
        current_state = game_environment._get_current_state()
        best_action = trained_agent.get_greedy_action(current_state)
        next_state, action_reward, is_game_over = game_environment.step(best_action)

    return game_environment.get_current_score()


def run_safe_pick_game(game_environment):
    """
    Play one complete game using only safe picks for strategy comparison.
    """
    game_environment.reset()
    is_game_over = False

    while is_game_over == False:
        next_state, action_reward, is_game_over = game_environment.step(0)

    return game_environment.get_current_score()


def plot_learning_curves(metrics, output_filename="diketo_learning_curves.png", show_plot=False):
    """
    Generate all required graphs for experimental evaluation.
    """
    if metrics is None:
        return
    
    rewards = metrics["rewards"]
    scores = metrics["scores"]
    rounds = metrics["rounds"]
    win_rates = metrics["win_rates"]

    # Newer training runs save this directly; older files calculate it here.
    if "round_one_rates" in metrics:
        round_one_rates = metrics["round_one_rates"]
    else:
        round_one_rates = calculate_milestone_rates(rounds, milestone_round=1)
    
    # Calculate moving averages for smoother curves
    if len(scores) >= 100:
        smoothed_scores = calculate_moving_average(scores, 100)
        smoothed_rewards = calculate_moving_average(rewards, 100)
        smoothed_rounds = calculate_moving_average(rounds, 100)
        smoothed_x_values = range(99, len(scores))
    else:
        smoothed_scores = scores
        smoothed_rewards = rewards
        smoothed_rounds = rounds
        smoothed_x_values = range(len(scores))
    
    # Create figure with 4 subplots
    figure, axes = plt.subplots(2, 2, figsize=(12, 10))
    figure.suptitle('Diketo Agent Learning Performance', fontsize=16, fontweight='bold')
    
    # Graph 1: Average Score per Episode
    axes[0, 0].plot(smoothed_x_values, smoothed_scores, color='blue', linewidth=1.5)
    axes[0, 0].set_title('Figure 1: Average Score per Episode', fontsize=12)
    axes[0, 0].set_xlabel('Training Episodes (100-episode windows)')
    axes[0, 0].set_ylabel('Average Score')
    axes[0, 0].grid(True, alpha=0.3)
    
    # Calculate final average score
    if len(smoothed_scores) >= 50:
        final_scores = smoothed_scores[-50:]
        final_avg = calculate_average(final_scores)
    else:
        final_avg = smoothed_scores[-1] if smoothed_scores else 0
    
    axes[0, 0].axhline(y=final_avg, color='red', linestyle='--', 
                       label=f'Final average: {final_avg:.1f}')
    axes[0, 0].legend()
    
    # Graph 2: Early milestone completion rate
    axes[0, 1].plot(round_one_rates, color='green', linewidth=1.5)
    axes[0, 1].set_title('Figure 2: Round 1 Completion Rate', fontsize=12)
    axes[0, 1].set_xlabel('Training Episodes')
    axes[0, 1].set_ylabel('Completion Rate (%)')
    axes[0, 1].set_ylim(0, 100)
    axes[0, 1].grid(True, alpha=0.3)
    
    if len(round_one_rates) > 0:
        axes[0, 1].axhline(y=round_one_rates[-1], color='red', linestyle='--',
                           label=f'Final round 1 rate: {round_one_rates[-1]:.1f}%')
        axes[0, 1].legend()
    
    # Graph 3: Average Round Completed, zoomed so small improvements are visible
    axes[1, 0].plot(smoothed_x_values, smoothed_rounds, color='orange', linewidth=1.5)
    axes[1, 0].set_title('Figure 3: Average Round Completed (Zoomed)', fontsize=12)
    axes[1, 0].set_xlabel('Training Episodes (100-episode windows)')
    axes[1, 0].set_ylabel('Average Completed Rounds')
    largest_round_average = find_largest_value(smoothed_rounds)
    y_axis_top = largest_round_average + 0.2

    if y_axis_top < 1.0:
        y_axis_top = 1.0

    axes[1, 0].set_ylim(0, y_axis_top)
    axes[1, 0].grid(True, alpha=0.3)
    axes[1, 0].axhline(y=1, color='green', linestyle='--', alpha=0.5, label='Milestone: Round 1')
    axes[1, 0].legend()
    
    # Graph 4: Performance Improvement Summary
    if len(scores) >= 1000:
        early_scores = scores[:500]
        late_scores = scores[-500:]
        early_average = calculate_average(early_scores)
        late_average = calculate_average(late_scores)
    else:
        halfway = len(scores) // 2
        early_scores = scores[:halfway]
        late_scores = scores[halfway:]
        early_average = calculate_average(early_scores)
        late_average = calculate_average(late_scores)
    
    if early_average != 0:
        improvement_percentage = ((late_average - early_average) / abs(early_average)) * 100
    else:
        improvement_percentage = 0
    
    bar_positions = [0, 1]
    bar_heights = [early_average, late_average]
    bar_colors = ['red', 'green']
    
    axes[1, 1].bar(bar_positions, bar_heights, color=bar_colors, width=0.6)
    axes[1, 1].set_title(f'Figure 4: Performance Improvement (+{improvement_percentage:.0f}%)', fontsize=12)
    axes[1, 1].set_ylabel('Average Score')
    axes[1, 1].set_xticks(bar_positions)
    axes[1, 1].set_xticklabels(['Early Training\n(First 500 episodes)', 'Late Training\n(Last 500 episodes)'])
    axes[1, 1].grid(True, alpha=0.3, axis='y')
    
    # Add value labels on bars
    for bar_index in range(len(bar_heights)):
        axes[1, 1].annotate(f'{bar_heights[bar_index]:.1f}', 
                           xy=(bar_positions[bar_index], bar_heights[bar_index]),
                           xytext=(0, 3), textcoords="offset points", 
                           ha='center', va='bottom')
    
    plt.tight_layout()
    plt.savefig(output_filename, dpi=150, bbox_inches='tight')

    # In assignment runs, saving the chart is usually more useful than opening a window.
    if show_plot:
        plt.show()
    else:
        plt.close(figure)
    
    # Print improvement statistics
    print("\n" + "=" * 60)
    print("PERFORMANCE IMPROVEMENT SUMMARY")
    print("=" * 60)
    print(f"Learning curve chart saved to {output_filename}")
    print(f"Early average score (first 500 episodes): {early_average:.2f}")
    print(f"Late average score (last 500 episodes): {late_average:.2f}")
    print(f"IMPROVEMENT: {improvement_percentage:.1f}% increase")
    
    if len(win_rates) > 0:
        print(f"Final full-game win rate: {win_rates[-1]:.1f}%")

    if len(round_one_rates) > 0:
        print(f"Final round 1 completion rate: {round_one_rates[-1]:.1f}%")
    
    if len(smoothed_rounds) > 0:
        print(f"Final average round completed: {smoothed_rounds[-1]:.1f} / 10")
    
    print("=" * 60)


def save_evaluation_summary(metrics, filename="evaluation_summary.txt", trained_agent=None):
    """
    Save a short text summary that can be included in an assignment report.
    """
    if metrics is None:
        return

    scores = metrics["scores"]
    rewards = metrics["rewards"]
    rounds = metrics["rounds"]
    win_rates = metrics["win_rates"]

    if "round_one_rates" in metrics:
        round_one_rates = metrics["round_one_rates"]
    else:
        round_one_rates = calculate_milestone_rates(rounds, milestone_round=1)

    if len(scores) >= 500:
        final_scores = scores[-500:]
        final_rewards = rewards[-500:]
        final_rounds = rounds[-500:]
    else:
        final_scores = scores
        final_rewards = rewards
        final_rounds = rounds

    best_score = find_largest_value(scores)

    final_win_rate = 0.0
    if len(win_rates) > 0:
        final_win_rate = win_rates[-1]

    final_round_one_rate = 0.0
    if len(round_one_rates) > 0:
        final_round_one_rate = round_one_rates[-1]

    action_counts = None
    most_common_action = "not available"
    most_common_count = 0

    if trained_agent is not None:
        action_counts = analyze_learned_policy(trained_agent)
        most_common_action, most_common_count = find_most_common_action(action_counts)

    with open(filename, "w") as file_handle:
        file_handle.write("Diketo Q-Learning Evaluation Summary\n")
        file_handle.write("=" * 40 + "\n")
        file_handle.write(f"Rules profile: {metrics.get('rules_profile', 'standard')}\n")
        file_handle.write(f"Episodes evaluated: {len(scores)}\n")
        file_handle.write(f"Best score achieved: {best_score}\n")
        file_handle.write(f"Average score in final window: {calculate_average(final_scores):.2f}\n")
        file_handle.write(f"Average reward in final window: {calculate_average(final_rewards):.2f}\n")
        file_handle.write(f"Average round in final window: {calculate_average(final_rounds):.2f}\n")
        file_handle.write(f"Final round 1 completion rate: {final_round_one_rate:.1f}%\n")
        file_handle.write(f"Final rolling win rate: {final_win_rate:.1f}%\n")
        file_handle.write("\nPolicy Analysis\n")
        file_handle.write("-" * 40 + "\n")
        file_handle.write(f"Most common learned action: {most_common_action}\n")
        file_handle.write(f"States using most common action: {most_common_count}\n")

        if action_counts is not None:
            for action_name, action_count in action_counts.items():
                file_handle.write(f"{action_name} states: {action_count}\n")

        file_handle.write("\nModel Limitations\n")
        file_handle.write("-" * 40 + "\n")
        file_handle.write("This project is a simplified RL model of Diketo.\n")
        file_handle.write("Physical timing, hand movement, and local rule variations are represented as probabilities.\n")
        file_handle.write("Versus mode compares separate attempts by score rather than simulating a full shared-pit rule set.\n")
        file_handle.write("The win-focused profile uses reward shaping to prioritize survival and full-round completion.\n")

    print(f"Evaluation summary saved to {filename}")


def evaluate_against_random_baseline(trained_agent, number_of_games=100):
    """
    Compare trained agent against random action baseline.
    """
    rules_profile = get_agent_rules_profile(trained_agent)
    
    # Test random baseline
    random_scores = []
    for game_index in range(number_of_games):
        game_environment = DiketoEnvironment(rules_profile=rules_profile)
        random_scores.append(run_random_game(game_environment))
    
    # Test trained agent greedily so evaluation reflects learned Q-values only.
    trained_scores = []
    for game_index in range(number_of_games):
        game_environment = DiketoEnvironment(rules_profile=rules_profile)
        trained_scores.append(run_greedy_agent_game(game_environment, trained_agent))
    
    # Calculate statistics
    random_average = calculate_average(random_scores)
    trained_average = calculate_average(trained_scores)
    
    if random_average != 0:
        improvement = ((trained_average - random_average) / abs(random_average)) * 100
    else:
        improvement = 0
    
    # Display results
    print("\n" + "=" * 60)
    print("BASELINE COMPARISON (Trained Agent vs Random Agent)")
    print("=" * 60)
    print(f"Random Agent - Average Score: {random_average:.2f}")
    print(f"Trained Agent - Average Score: {trained_average:.2f}")
    print(f"IMPROVEMENT: {improvement:.1f}%")
    print("=" * 60)
    
    return random_scores, trained_scores


def compare_action_strategies(trained_agent, number_of_games=100):
    """
    Compare different action selection strategies.
    """
    rules_profile = get_agent_rules_profile(trained_agent)
    # Strategy 1: Always use greedy actions (no exploration)
    greedy_scores = []
    for game_index in range(number_of_games):
        game_environment = DiketoEnvironment(rules_profile=rules_profile)
        greedy_scores.append(run_greedy_agent_game(game_environment, trained_agent))
    
    # Strategy 2: Always use safe picks (action 0)
    safe_scores = []
    for game_index in range(number_of_games):
        game_environment = DiketoEnvironment(rules_profile=rules_profile)
        safe_scores.append(run_safe_pick_game(game_environment))
    
    # Calculate averages
    greedy_average = calculate_average(greedy_scores)
    safe_average = calculate_average(safe_scores)
    
    # Display comparison
    print("\n" + "=" * 60)
    print("ACTION STRATEGY COMPARISON")
    print("=" * 60)
    print(f"Always Safe Picks - Average Score: {safe_average:.2f}")
    print(f"Always Greedy (from Q-table) - Average Score: {greedy_average:.2f}")
    
    if safe_average > 0:
        greedy_improvement = ((greedy_average - safe_average) / safe_average) * 100
        print(f"Greedy strategy improvement: {greedy_improvement:.1f}%")
    
    print("=" * 60)


# Main execution
if __name__ == "__main__":
    print("=== Diketo Agent Evaluation ===\n")
    
    # Load training metrics
    training_metrics = load_training_metrics("training_metrics.pkl")
    
    if training_metrics is not None:
        try:
            saved_agent = load_trained_agent()
        except FileNotFoundError:
            saved_agent = None

        # Generate learning curves
        plot_learning_curves(training_metrics)
        save_evaluation_summary(training_metrics, trained_agent=saved_agent)
    
    # Train a fresh agent for baseline comparison
    print("\nTraining fresh agent for baseline comparison...")
    fresh_agent, _, _, _, _ = train_agent(
        number_of_episodes=3000,
        show_progress=False,
        rules_profile="win_focused",
    )
    
    # Run evaluations
    evaluate_against_random_baseline(fresh_agent, number_of_games=100)
    compare_action_strategies(fresh_agent, number_of_games=100)
    
    # Display learned Q-table sample
    print("\nSample of Learned Q-Table (Top States):")
    fresh_agent.display_q_table(top_n=5)
