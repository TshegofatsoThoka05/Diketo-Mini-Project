"""
Complete Test Suite for Diketo RL Project
Tests environment, Q-learning agent, training, and evaluation
"""

import random
import os
import numpy as np
from environment import DiketoEnvironment
from Q_learning import QLearningAgent


def test_environment_initialization():
    """Test that environment initializes correctly"""
    print("\n--- Testing Environment Initialization ---")
    
    game_env = DiketoEnvironment()
    
    # Test 1: Initial state
    initial_state = game_env.reset()
    if initial_state == (10, 1, 0):
        print("  PASS - Initial state is (10, 1, 0)")
    else:
        print(f"  FAIL - Initial state is {initial_state}, expected (10, 1, 0)")
        return False
    
    # Test 2: Score starts at 0
    if game_env.get_current_score() == 0:
        print("  PASS - Initial score is 0")
    else:
        print(f"  FAIL - Initial score is {game_env.get_current_score()}, expected 0")
        return False
    
    # Test 3: Game not over at start
    if game_env.is_game_over == False:
        print("  PASS - Game is not over at start")
    else:
        print("  FAIL - Game should not be over at start")
        return False
    
    print("  All environment initialization tests passed!")
    return True


def test_environment_actions():
    """Test that environment actions work correctly"""
    print("\n--- Testing Environment Actions ---")
    
    game_env = DiketoEnvironment()
    game_env.reset()
    
    # Test 1: Safe pick (action 0) should succeed most of the time
    success_count = 0
    for attempt in range(100):
        game_env.reset()
        game_env.stones_remaining = 10
        next_state, reward, is_done = game_env.step(0)
        if reward > 0:
            success_count = success_count + 1
    
    if success_count >= 85:
        print(f"  PASS - Safe pick succeeded {success_count}% of the time (expected ~90%)")
    else:
        print(f"  FAIL - Safe pick succeeded {success_count}% of the time (expected ~90%)")
        return False
    
    # Test 2: Invalid action raises error
    error_raised = False
    game_env.reset()
    try:
        game_env.step(99)
    except ValueError:
        error_raised = True
    
    if error_raised == True:
        print("  PASS - Invalid action correctly raises ValueError")
    else:
        print("  FAIL - Invalid action did not raise error")
        return False
    
    # Test 3: Game ends after failure
    game_env.reset()
    game_env.ACTION_SUCCESS_PROBABILITY = [0.0, 0.0, 0.0]
    next_state, reward, is_done = game_env.step(0)
    game_env.ACTION_SUCCESS_PROBABILITY = [0.90, 0.60, 0.40]
    
    if is_done == True:
        print("  PASS - Game ends correctly after failure")
    else:
        print("  FAIL - Game should end after failure")
        return False
    
    print("  All environment action tests passed!")
    return True


def test_reward_score_alignment():
    """Test that rewards and penalties update score in the expected direction"""
    print("\n--- Testing Reward and Score Alignment ---")

    game_env = DiketoEnvironment(rules_profile="win_focused")
    game_env.ACTION_SUCCESS_PROBABILITY = [1.0, 1.0, 1.0]

    next_state, reward, is_done = game_env.step(0)
    expected_reward = game_env.ACTION_SUCCESS_REWARD[0]

    if reward != expected_reward:
        print(f"  FAIL - Expected safe pick reward {expected_reward}, got {reward}")
        return False

    if game_env.get_current_score() != expected_reward:
        print(
            f"  FAIL - Safe pick score should be {expected_reward}, "
            f"got {game_env.get_current_score()}"
        )
        return False

    game_env.ACTION_SUCCESS_PROBABILITY = [0.0, 0.0, 0.0]
    score_before_failure = game_env.get_current_score()
    next_state, penalty, is_done = game_env.step(0)
    expected_penalty = game_env.ACTION_FAILURE_PENALTY[0]
    expected_score = score_before_failure + expected_penalty

    if penalty != expected_penalty:
        print(f"  FAIL - Expected safe pick penalty {expected_penalty}, got {penalty}")
        return False

    if game_env.get_current_score() != expected_score:
        print(
            f"  FAIL - Safe pick failure should reduce score to {expected_score}, "
            f"got {game_env.get_current_score()}"
        )
        return False

    game_env = DiketoEnvironment(rules_profile="win_focused")
    game_env.ACTION_SUCCESS_PROBABILITY = [1.0, 1.0, 1.0]
    score_before_risky = game_env.get_current_score()
    next_state, risky_reward, is_done = game_env.step(1)
    expected_risky_score = score_before_risky + game_env.ACTION_SUCCESS_REWARD[1]

    expected_risky_reward = game_env.ACTION_SUCCESS_REWARD[1]

    if risky_reward != expected_risky_reward:
        print(
            f"  FAIL - Risky-pick success should apply reward "
            f"{expected_risky_reward}, got {risky_reward}"
        )
        return False

    if game_env.get_current_score() != expected_risky_score:
        print(
            f"  FAIL - Risky-pick success should update score to {expected_risky_score}, "
            f"got {game_env.get_current_score()}"
        )
        return False

    if is_done == True:
        print("  FAIL - Risky-pick success should not end the game")
        return False

    game_env = DiketoEnvironment(rules_profile="win_focused")
    game_env.ACTION_SUCCESS_PROBABILITY = [1.0, 1.0, 1.0]
    score_before_multi = game_env.get_current_score()
    next_state, multi_reward, is_done = game_env.step(2)
    expected_multi_score = score_before_multi + game_env.ACTION_SUCCESS_REWARD[2]

    expected_multi_reward = game_env.ACTION_SUCCESS_REWARD[2]

    if multi_reward != expected_multi_reward:
        print(
            f"  FAIL - Multi-pick success should apply reward "
            f"{expected_multi_reward}, got {multi_reward}"
        )
        return False

    if game_env.get_current_score() != expected_multi_score:
        print(
            f"  FAIL - Multi-pick success should update score to {expected_multi_score}, "
            f"got {game_env.get_current_score()}"
        )
        return False

    if is_done == True:
        print("  FAIL - Multi-pick success should not end the game")
        return False

    game_env = DiketoEnvironment(rules_profile="win_focused")
    game_env.ACTION_SUCCESS_PROBABILITY = [0.0, 0.0, 0.0]
    next_state, failure_reward, is_done = game_env.step(0)

    if game_env.get_current_score() >= 0:
        print("  FAIL - Failure from zero score should be allowed to make score negative")
        return False

    if is_done == False:
        print("  FAIL - Dropping the ghoen should end the game")
        return False

    print("  PASS - Score follows declared rewards, and only failed drops end attempts")
    return True


def test_agent_initialization():
    """Test that Q-learning agent initializes correctly"""
    print("\n--- Testing Agent Initialization ---")
    
    learning_agent = QLearningAgent()
    
    # Test 1: Default hyperparameters
    if learning_agent.learning_rate == 0.1:
        print("  PASS - Learning rate is 0.1")
    else:
        print(f"  FAIL - Learning rate is {learning_agent.learning_rate}, expected 0.1")
        return False
    
    if learning_agent.exploration_rate == 1.0:
        print("  PASS - Exploration rate is 1.0")
    else:
        print(f"  FAIL - Exploration rate is {learning_agent.exploration_rate}, expected 1.0")
        return False
    
    if learning_agent.discount_factor == 0.95:
        print("  PASS - Discount factor is 0.95")
    else:
        print(f"  FAIL - Discount factor is {learning_agent.discount_factor}, expected 0.95")
        return False
    
    # Test 2: Q-table starts empty
    if learning_agent.get_number_of_states_learned() == 0:
        print("  PASS - Q-table starts empty")
    else:
        print(f"  FAIL - Q-table has {learning_agent.get_number_of_states_learned()} states at start")
        return False
    
    print("  All agent initialization tests passed!")
    return True


def test_agent_action_selection():
    """Test agent's action selection logic"""
    print("\n--- Testing Agent Action Selection ---")
    
    learning_agent = QLearningAgent()
    sample_state = (10, 1, 0)
    
    # Test 1: High exploration rate explores different actions
    learning_agent.exploration_rate = 1.0
    actions_chosen = []
    
    for attempt in range(50):
        action = learning_agent.select_action(sample_state)
        actions_chosen.append(action)
    
    unique_actions = []
    for action in actions_chosen:
        if action not in unique_actions:
            unique_actions.append(action)
    
    if len(unique_actions) > 1:
        print(f"  PASS - High exploration rate explores {len(unique_actions)} different actions")
    else:
        print("  FAIL - High exploration rate always picks same action")
        return False
    
    # Test 2: Zero exploration rate exploits (picks best action)
    learning_agent.exploration_rate = 0.0
    learning_agent.q_table[sample_state] = np.array([1.0, 5.0, 3.0])
    
    best_action = learning_agent.select_action(sample_state)
    
    if best_action == 1:
        print("  PASS - Zero exploration rate picks action with highest Q-value (risky_pick)")
    else:
        print(f"  FAIL - Expected action 1, got {best_action}")
        return False
    
    # Test 3: Allowed actions filter works
    filtered_action = learning_agent.select_action(sample_state, allowed_actions=[0, 2])
    
    if filtered_action in [0, 2]:
        print("  PASS - Allowed actions filter works correctly")
    else:
        print(f"  FAIL - Action {filtered_action} not in allowed actions [0, 2]")
        return False

    # Test 4: Greedy action ignores exploration and always uses learned Q-values
    learning_agent.exploration_rate = 1.0
    greedy_action = learning_agent.get_greedy_action(sample_state)

    if greedy_action == 1:
        print("  PASS - Greedy action uses best Q-value without exploration")
    else:
        print(f"  FAIL - Expected greedy action 1, got {greedy_action}")
        return False
    
    print("  All agent action selection tests passed!")
    return True


def test_q_learning_update():
    """Test Q-learning update formula"""
    print("\n--- Testing Q-Learning Update ---")
    
    learning_agent = QLearningAgent(learning_rate=0.1, discount_factor=0.9)
    current_state = (10, 1, 0)
    next_state = (9, 1, 1)
    
    # Setup initial Q-values
    learning_agent.q_table[current_state] = np.array([0.0, 0.0, 0.0])
    learning_agent.q_table[next_state] = np.array([10.0, 5.0, 2.0])
    
    # Perform update
    immediate_reward = 5.0
    learning_agent.update_q_value(current_state, 0, immediate_reward, next_state, is_episode_over=False)
    
    # Calculate expected value manually
    # Q(s,a) = Q(s,a) + alpha * [r + gamma * max Q(s') - Q(s,a)]
    # = 0 + 0.1 * [5 + 0.9 * 10 - 0] = 0.1 * (5 + 9) = 0.1 * 14 = 1.4
    expected_value = 1.4
    actual_value = learning_agent.q_table[current_state][0]
    
    difference = abs(actual_value - expected_value)
    if difference < 0.01:
        print(f"  PASS - Q-update correct: got {actual_value:.2f}, expected {expected_value:.2f}")
    else:
        print(f"  FAIL - Q-update incorrect: got {actual_value:.2f}, expected {expected_value:.2f}")
        return False
    
    # Test with episode over (no future reward)
    learning_agent.q_table[current_state] = np.array([0.0, 0.0, 0.0])
    learning_agent.update_q_value(current_state, 0, immediate_reward, next_state, is_episode_over=True)
    
    expected_value_no_future = 0.1 * immediate_reward  # 0.1 * 5 = 0.5
    actual_value_no_future = learning_agent.q_table[current_state][0]
    
    difference = abs(actual_value_no_future - expected_value_no_future)
    if difference < 0.01:
        print(f"  PASS - Episode end correctly zeros future reward: got {actual_value_no_future:.2f}")
    else:
        print(f"  FAIL - Episode end should zero future reward, got {actual_value_no_future:.2f}")
        return False
    
    print("  All Q-learning update tests passed!")
    return True


def test_exploration_decay():
    """Test exploration rate decay"""
    print("\n--- Testing Exploration Decay ---")
    
    learning_agent = QLearningAgent(exploration_rate=1.0, exploration_decay=0.5, minimum_exploration=0.1)
    
    # Apply decay multiple times
    decay_count = 0
    while decay_count < 5:
        learning_agent.reduce_exploration()
        decay_count = decay_count + 1
    
    # The raw decay value after five updates is 0.5^5 = 0.03125, so the
    # agent should clamp exploration_rate to the configured minimum of 0.1.
    if learning_agent.exploration_rate == 0.1:
        print("  PASS - Exploration rate decayed correctly to minimum floor")
    else:
        print(f"  FAIL - Exploration rate is {learning_agent.exploration_rate}")
        return False
    
    # Test minimum floor
    for _ in range(10):
        learning_agent.reduce_exploration()
    
    if learning_agent.exploration_rate >= 0.1:
        print("  PASS - Exploration rate respects minimum floor (0.1)")
    else:
        print(f"  FAIL - Exploration rate {learning_agent.exploration_rate} below minimum 0.1")
        return False
    
    print("  All exploration decay tests passed!")
    return True


def test_full_episode():
    """Test that a full episode runs without errors"""
    print("\n--- Testing Full Episode Execution ---")
    
    game_env = DiketoEnvironment()
    learning_agent = QLearningAgent(exploration_rate=1.0)
    
    # Run one episode
    total_reward, final_score = learning_agent.run_one_episode(game_env)
    
    if total_reward != 0 or final_score != 0:
        print(f"  PASS - Episode completed with total reward: {total_reward:.2f}, score: {final_score}")
    else:
        print("  PASS - Episode completed")
    
    # Check that something was learned
    states_learned = learning_agent.get_number_of_states_learned()
    if states_learned > 0:
        print(f"  PASS - Agent learned {states_learned} states in one episode")
    else:
        print("  FAIL - Agent learned no states")
        return False
    
    print("  All full episode tests passed!")
    return True


def test_training_loop():
    """Test that training runs correctly"""
    print("\n--- Testing Training Loop ---")
    
    from train import train_agent
    
    # Train for small number of episodes
    trained_agent, rewards, scores, rounds, win_rates = train_agent(number_of_episodes=100, show_progress=False)
    
    # Test 1: Metrics were recorded
    if len(rewards) == 100:
        print("  PASS - Training recorded 100 episodes of rewards")
    else:
        print(f"  FAIL - Expected 100 rewards, got {len(rewards)}")
        return False
    
    if len(scores) == 100:
        print("  PASS - Training recorded 100 episodes of scores")
    else:
        print(f"  FAIL - Expected 100 scores, got {len(scores)}")
        return False
    
    if len(win_rates) == 100:
        print("  PASS - Training recorded 100 episodes of win rates")
    else:
        print(f"  FAIL - Expected 100 win rates, got {len(win_rates)}")
        return False
    
    # Test 2: Agent learned something
    if trained_agent.get_number_of_states_learned() > 0:
        print(f"  PASS - Agent learned {trained_agent.get_number_of_states_learned()} states")
    else:
        print("  FAIL - Agent learned no states")
        return False
    
    print("  All training loop tests passed!")
    return True


def test_baseline_comparison():
    """Test baseline comparison function"""
    print("\n--- Testing Baseline Comparison ---")
    
    from train import train_agent
    from evaluate import evaluate_against_random_baseline
    
    # Train a quick agent
    trained_agent, _, _, _, _ = train_agent(number_of_episodes=100, show_progress=False)
    
    # Run baseline comparison
    random_scores, trained_scores = evaluate_against_random_baseline(trained_agent, number_of_games=20)
    
    if len(random_scores) == 20 and len(trained_scores) == 20:
        print("  PASS - Baseline comparison ran with 20 games each")
    else:
        print("  FAIL - Baseline comparison didn't record correct number of games")
        return False
    
    print("  All baseline comparison tests passed!")
    return True


def test_agent_save_and_load():
    """Test that a trained agent can be saved and loaded for replay"""
    print("\n--- Testing Agent Save and Load ---")

    from train import save_trained_agent, load_trained_agent

    filename = "test_trained_agent.pkl"
    learning_agent = QLearningAgent(exploration_rate=0.0)
    sample_state = (10, 1, 0)
    learning_agent.q_table[sample_state] = np.array([1.0, 7.0, 3.0])

    save_trained_agent(learning_agent, filename)
    loaded_agent = load_trained_agent(filename)

    # Remove the temporary test file after loading so the project folder stays tidy.
    if os.path.exists(filename):
        os.remove(filename)

    loaded_action = loaded_agent.get_greedy_action(sample_state)

    if loaded_action == 1:
        print("  PASS - Saved and loaded agent keeps learned Q-values")
    else:
        print(f"  FAIL - Expected loaded action 1, got {loaded_action}")
        return False

    print("  All agent save/load tests passed!")
    return True


def test_training_csv_export():
    """Test that training metrics can be exported to CSV"""
    print("\n--- Testing Training CSV Export ---")

    from train import save_training_metrics_csv

    filename = "test_training_metrics.csv"
    save_training_metrics_csv(
        episode_rewards=[1.0, 2.0],
        episode_scores=[10, 20],
        episode_rounds=[0, 1],
        win_rates=[0.0, 50.0],
        filename=filename,
    )

    if os.path.exists(filename) == False:
        print("  FAIL - CSV file was not created")
        return False

    with open(filename, "r") as file_handle:
        csv_content = file_handle.read()

    os.remove(filename)

    if "episode,reward,score,rounds_completed,win_rate,round_one_rate" in csv_content:
        print("  PASS - CSV export includes expected header")
    else:
        print("  FAIL - CSV export header is missing or incorrect")
        return False

    print("  All training CSV export tests passed!")
    return True


def test_policy_analysis():
    """Test that evaluation can summarize learned action preferences"""
    print("\n--- Testing Policy Analysis ---")

    from evaluate import analyze_learned_policy, find_most_common_action

    learning_agent = QLearningAgent(exploration_rate=0.0)
    learning_agent.q_table[(10, 1, 0)] = np.array([5.0, 1.0, 0.0])
    learning_agent.q_table[(9, 1, 0)] = np.array([1.0, 8.0, 0.0])

    action_counts = analyze_learned_policy(learning_agent)
    most_common_action, most_common_count = find_most_common_action(action_counts)

    if action_counts["safe_pick"] == 1 and action_counts["risky_pick"] == 1:
        print("  PASS - Policy analysis counts best actions correctly")
    else:
        print("  FAIL - Policy analysis returned incorrect action counts")
        return False

    if most_common_count >= 1 and most_common_action in action_counts:
        print("  PASS - Most common action summary works")
    else:
        print("  FAIL - Most common action summary is invalid")
        return False

    print("  All policy analysis tests passed!")
    return True


def test_replay_helpers():
    """Test replay helper functions without running a full printed replay"""
    print("\n--- Testing Replay Helpers ---")

    from replay import get_outcome_label

    if get_outcome_label(-10, True) != "FAILED":
        print("  FAIL - Negative rewards should display as FAILED")
        return False

    if get_outcome_label(100, True) != "GAME WON":
        print("  FAIL - Positive terminal rewards should display as GAME WON")
        return False

    if get_outcome_label(5, False) != "SUCCESS":
        print("  FAIL - Positive non-terminal rewards should display as SUCCESS")
        return False

    print("  All replay helper tests passed!")
    return True


def test_pyqt_demo_import():
    """Test that the PyQt demo module can be imported"""
    print("\n--- Testing PyQt Demo Import ---")

    try:
        import pyqt_demo
    except Exception as error:
        print(f"  FAIL - PyQt demo module could not be imported: {error}")
        return False

    if hasattr(pyqt_demo, "DiketoPyQtDemo"):
        print("  PASS - PyQt5 demo class is available")
    else:
        print("  FAIL - DiketoPyQtDemo class was not found")
        return False

    print("  PyQt demo import test passed!")
    return True


def run_all_tests():
    """Run all tests and display summary"""
    print("\n" + "=" * 60)
    print("DIKETO RL PROJECT - COMPLETE TEST SUITE")
    print("=" * 60)
    
    test_results = []
    
    # Run each test
    test_results.append(("Environment Initialization", test_environment_initialization()))
    test_results.append(("Environment Actions", test_environment_actions()))
    test_results.append(("Reward and Score Alignment", test_reward_score_alignment()))
    test_results.append(("Agent Initialization", test_agent_initialization()))
    test_results.append(("Agent Action Selection", test_agent_action_selection()))
    test_results.append(("Q-Learning Update", test_q_learning_update()))
    test_results.append(("Exploration Decay", test_exploration_decay()))
    test_results.append(("Full Episode", test_full_episode()))
    test_results.append(("Training Loop", test_training_loop()))
    test_results.append(("Baseline Comparison", test_baseline_comparison()))
    test_results.append(("Agent Save and Load", test_agent_save_and_load()))
    test_results.append(("Training CSV Export", test_training_csv_export()))
    test_results.append(("Policy Analysis", test_policy_analysis()))
    test_results.append(("Replay Helpers", test_replay_helpers()))
    test_results.append(("PyQt Demo Import", test_pyqt_demo_import()))
    
    # Print summary
    print("\n" + "=" * 60)
    print("TEST SUMMARY")
    print("=" * 60)
    
    passed_count = 0
    failed_count = 0
    
    for test_name, test_passed in test_results:
        if test_passed == True:
            print(f"  PASS - {test_name}")
            passed_count = passed_count + 1
        else:
            print(f"  FAIL - {test_name}")
            failed_count = failed_count + 1
    
    print("-" * 60)
    print(f"Total: {passed_count} passed, {failed_count} failed, {len(test_results)} total")
    print("=" * 60)
    
    if failed_count == 0:
        print("\n All tests passed! Your Diketo RL project is ready to run.")
        return True
    else:
        print("\n Some tests failed. Please review the output above.")
        return False


# Run all tests
if __name__ == "__main__":
    all_passed = run_all_tests()
    
    if all_passed == True:
        print("\n" + "=" * 60)
        print("NEXT STEPS:")
        print("=" * 60)
        print("1. Run 'py train.py' to train the agent")
        print("2. Run 'py evaluate.py' to generate graphs")
        print("3. Run 'py replay.py' to watch a trained-agent replay")
        print("4. Run 'py pyqt_demo.py' to open the visual game demo")
        print("6. Check 'diketo_learning_curves.png' for performance graphs")
