"""
Q-Learning Agent for Diketo
State space: 11 stones (0-10) x 10 rounds x 5 score buckets = 550 states
Actions: 0 = safe_pick, 1 = risky_pick, 2 = multi_pick
"""

import numpy as np
import random
from collections import defaultdict


class QLearningAgent:
    """
    Tabular Q-Learning agent for Diketo environment.
    
    Hyperparameters:
        learning_rate (alpha): step size for Q-updates
        discount_factor (gamma): weight of future rewards
        exploration_rate (epsilon): probability of exploring vs exploiting
        exploration_decay: multiplicative decay per episode
        minimum_exploration: floor for exploration rate
    """

    NUMBER_OF_ACTIONS = 3
    ACTION_NAMES = ["safe_pick", "risky_pick", "multi_pick"]

    def __init__(
        self,
        learning_rate: float = 0.1,
        discount_factor: float = 0.95,
        exploration_rate: float = 1.0,
        exploration_decay: float = 0.995,
        minimum_exploration: float = 0.01,
    ):
        # Q-table maps state tuples to NumPy arrays of Q-values for each action
        self.q_table = defaultdict(lambda: np.zeros(self.NUMBER_OF_ACTIONS))

        self.learning_rate = learning_rate
        self.discount_factor = discount_factor
        self.exploration_rate = exploration_rate
        self.exploration_decay = exploration_decay
        self.minimum_exploration = minimum_exploration

        self.training_history = {
            "episode_rewards": [],
            "episode_scores": [],
        }

    def get_all_action_indices(self) -> list:
        """Return every valid action index for the environment."""
        action_indices = []
        for action_index in range(self.NUMBER_OF_ACTIONS):
            action_indices.append(action_index)
        return action_indices

    def select_action(self, current_state: tuple, allowed_actions: list = None) -> int:
        """
        Epsilon-greedy action selection.
        
        With probability exploration_rate: choose random action (explore)
        With probability 1 - exploration_rate: choose best known action (exploit)
        """
        # Use all actions by default so callers only pass allowed_actions for special cases.
        if allowed_actions is None:
            allowed_actions = self.get_all_action_indices()

        if len(allowed_actions) == 0:
            raise ValueError("allowed_actions must contain at least one action.")

        # Exploration branch: try a random valid action so the agent can discover new rewards.
        random_number = random.random()
        if random_number < self.exploration_rate:
            random_index = random.randint(0, len(allowed_actions) - 1)
            return allowed_actions[random_index]

        # Exploitation branch: use the best action currently stored in the Q-table.
        return self.get_greedy_action(current_state, allowed_actions)

    def get_greedy_action(self, current_state: tuple, allowed_actions: list = None) -> int:
        """
        Return the best known action for a state without using random exploration.

        This is useful during evaluation because performance should be measured
        from learned Q-values, not from exploratory random moves.
        """
        if allowed_actions is None:
            allowed_actions = self.get_all_action_indices()

        if len(allowed_actions) == 0:
            raise ValueError("allowed_actions must contain at least one action.")

        action_values = self.q_table[current_state]
        
        # Compare only allowed actions so the method works for filtered action sets too.
        best_action = allowed_actions[0]
        best_value = action_values[best_action]
        
        for action_index in range(1, len(allowed_actions)):
            current_action = allowed_actions[action_index]
            current_value = action_values[current_action]
            if current_value > best_value:
                best_value = current_value
                best_action = current_action
        
        return best_action

    def update_q_value(
        self,
        current_state: tuple,
        chosen_action: int,
        immediate_reward: float,
        next_state: tuple,
        is_episode_over: bool,
    ) -> None:
        """
        Bellman Q-update formula:
        Q(s,a) <- Q(s,a) + alpha * [r + gamma * max Q(s',a') - Q(s,a)]
        """
        current_q_value = self.q_table[current_state][chosen_action]
        
        # Calculate maximum future Q-value
        if is_episode_over == True:
            max_future_q_value = 0.0
        else:
            next_state_values = self.q_table[next_state]
            max_future_q_value = next_state_values[0]
            
            # Loop through remaining actions to find maximum
            for action_index in range(1, self.NUMBER_OF_ACTIONS):
                if next_state_values[action_index] > max_future_q_value:
                    max_future_q_value = next_state_values[action_index]
        
        temporal_difference_target = immediate_reward + self.discount_factor * max_future_q_value
        temporal_difference_error = temporal_difference_target - current_q_value
        
        self.q_table[current_state][chosen_action] = current_q_value + self.learning_rate * temporal_difference_error

    def reduce_exploration(self) -> None:
        """Reduce exploration rate after each episode, but never below minimum."""
        new_exploration_rate = self.exploration_rate * self.exploration_decay
        
        if new_exploration_rate < self.minimum_exploration:
            self.exploration_rate = self.minimum_exploration
        else:
            self.exploration_rate = new_exploration_rate

    def run_one_episode(self, game_environment) -> tuple:
        """Run one full episode, update Q-table, decay epsilon, record results."""
        current_state = game_environment.reset()
        total_episode_reward = 0.0
        is_episode_over = False
        step_count = 0
        max_steps = 2000  # Safety limit to prevent infinite loops

        # Loop until episode ends or max steps reached
        while is_episode_over == False and step_count < max_steps:
            chosen_action = self.select_action(current_state)
            next_state, action_reward, is_episode_over = game_environment.step(chosen_action)
            self.update_q_value(current_state, chosen_action, action_reward, next_state, is_episode_over)
            current_state = next_state
            total_episode_reward = total_episode_reward + action_reward
            step_count = step_count + 1

        self.reduce_exploration()
        self.save_episode_results(total_episode_reward, game_environment.get_current_score())
        return total_episode_reward, game_environment.get_current_score()

    def save_episode_results(self, total_reward: float, final_score: int) -> None:
        """Append episode outcomes to training history."""
        self.training_history["episode_rewards"].append(total_reward)
        self.training_history["episode_scores"].append(final_score)

    def export_q_table(self) -> dict:
        """
        Convert the Q-table into plain Python data that can be saved safely.

        The live Q-table uses a defaultdict with a lambda factory, which is
        convenient while training but awkward to pickle directly.
        """
        q_table_data = {}

        for game_state, action_values in self.q_table.items():
            q_table_data[game_state] = action_values.tolist()

        return q_table_data

    def import_q_table(self, q_table_data: dict) -> None:
        """
        Restore Q-values from plain Python data saved by export_q_table().
        """
        self.q_table = defaultdict(lambda: np.zeros(self.NUMBER_OF_ACTIONS))

        for game_state, action_values in q_table_data.items():
            restored_state = tuple(game_state)
            self.q_table[restored_state] = np.array(action_values)

    def get_number_of_states_learned(self) -> int:
        """Return number of states visited (rows in Q-table)."""
        return len(self.q_table)

    def get_best_action_for_state(self, current_state: tuple) -> tuple:
        """
        Return (action_index, action_name, q_value) for best action in state.
        Uses a loop to find the maximum Q-value.
        """
        action_values = self.q_table[current_state]
        best_action_index = self.get_greedy_action(current_state)
        best_action_value = action_values[best_action_index]
        
        return best_action_index, self.ACTION_NAMES[best_action_index], float(best_action_value)

    def display_q_table(self, top_n: int = 10) -> None:
        """Print top_n most-visited states with their Q-values."""
        print(f"\n{'State':<22} {'safe':>8} {'risky':>8} {'multi':>8}  best")
        print("-" * 60)
        
        # Sort states by maximum Q-value (most important states first)
        state_items = []
        for game_state, action_values in self.q_table.items():
            max_value = action_values[0]
            for action_index in range(1, self.NUMBER_OF_ACTIONS):
                if action_values[action_index] > max_value:
                    max_value = action_values[action_index]
            state_items.append((game_state, action_values, max_value))
        
        # Sort by max_value descending
        for i in range(len(state_items)):
            for j in range(i + 1, len(state_items)):
                if state_items[j][2] > state_items[i][2]:
                    state_items[i], state_items[j] = state_items[j], state_items[i]
        
        # Display top_n states
        for i in range(min(top_n, len(state_items))):
            game_state, action_values, _ = state_items[i]
            
            # Find best action using a loop
            best_action_index = 0
            for action_index in range(1, self.NUMBER_OF_ACTIONS):
                if action_values[action_index] > action_values[best_action_index]:
                    best_action_index = action_index
            
            best_action_name = self.ACTION_NAMES[best_action_index]
            print(f"{str(game_state):<22} {action_values[0]:>8.2f} {action_values[1]:>8.2f} {action_values[2]:>8.2f}  {best_action_name}")


# Smoke tests
if __name__ == "__main__":
    print("=== QLearningAgent smoke-tests ===\n")
    all_tests_passed = True

    # Test 1: initialisation
    test_agent = QLearningAgent()
    
    if test_agent.exploration_rate != 1.0:
        print("Test 1 FAIL - exploration_rate should be 1.0")
        all_tests_passed = False
    elif test_agent.learning_rate != 0.1:
        print("Test 1 FAIL - learning_rate should be 0.1")
        all_tests_passed = False
    elif test_agent.discount_factor != 0.95:
        print("Test 1 FAIL - discount_factor should be 0.95")
        all_tests_passed = False
    else:
        print("Test 1 PASS - initialises with correct hyperparameters")

    # Test 2: high exploration rate gives random actions
    sample_state = (10, 1, 0)
    chosen_actions = []
    for _ in range(300):
        chosen_actions.append(test_agent.select_action(sample_state))
    
    unique_actions = []
    for action in chosen_actions:
        if action not in unique_actions:
            unique_actions.append(action)
    
    if len(unique_actions) <= 1:
        print("Test 2 FAIL - exploration should produce multiple actions")
        all_tests_passed = False
    else:
        print("Test 2 PASS - high exploration explores all actions")

    # Test 3: zero exploration gives greedy action
    test_agent.exploration_rate = 0.0
    test_agent.q_table[(5, 3, 2)] = np.array([1.0, 5.0, 2.0])
    selected_action = test_agent.select_action((5, 3, 2))
    
    if selected_action != 1:
        print(f"Test 3 FAIL - expected action 1, got {selected_action}")
        all_tests_passed = False
    else:
        print("Test 3 PASS - greedy picks highest Q-value action")

    # Test 4: Q-update formula correct
    update_tester = QLearningAgent(learning_rate=0.1, discount_factor=0.95, exploration_rate=0.0)
    update_tester.q_table[(10, 1, 0)] = np.zeros(3)
    update_tester.q_table[(9, 1, 1)] = np.array([5.0, 3.0, 1.0])
    update_tester.update_q_value((10, 1, 0), 0, 20.0, (9, 1, 1), is_episode_over=False)
    expected_value = 0.1 * (20.0 + 0.95 * 5.0)
    
    if abs(update_tester.q_table[(10, 1, 0)][0] - expected_value) >= 1e-9:
        print(f"Test 4 FAIL - expected {expected_value:.4f}, got {update_tester.q_table[(10,1,0)][0]:.4f}")
        all_tests_passed = False
    else:
        print(f"Test 4 PASS - Q-update correct ({update_tester.q_table[(10,1,0)][0]:.4f})")

    # Test 5: episode end zeros future reward
    zero_future_tester = QLearningAgent(learning_rate=0.1, discount_factor=0.95, exploration_rate=0.0)
    zero_future_tester.q_table[(1, 10, 4)] = np.zeros(3)
    zero_future_tester.update_q_value((1, 10, 4), 0, 50.0, (0, 10, 4), is_episode_over=True)
    
    if abs(zero_future_tester.q_table[(1, 10, 4)][0] - 5.0) >= 1e-9:
        print("Test 5 FAIL - episode end should zero future reward")
        all_tests_passed = False
    else:
        print("Test 5 PASS - episode end zeros future reward")

    # Test 6: exploration decay with minimum floor
    decay_tester = QLearningAgent(exploration_rate=1.0, exploration_decay=0.995, minimum_exploration=0.01)
    for _ in range(2000):
        decay_tester.reduce_exploration()
    
    if decay_tester.exploration_rate < 0.01 or decay_tester.exploration_rate > 0.02:
        print(f"Test 6 FAIL - exploration_rate {decay_tester.exploration_rate:.4f} outside expected range")
        all_tests_passed = False
    else:
        print(f"Test 6 PASS - exploration decayed to {decay_tester.exploration_rate:.4f}, floor respected")

    # Test 7: allowed actions filter works
    filter_tester = QLearningAgent(exploration_rate=0.0)
    filter_tester.q_table[(3, 2, 1)] = np.array([10.0, 20.0, 5.0])
    filtered_result = filter_tester.select_action((3, 2, 1), allowed_actions=[0, 2])
    
    if filtered_result not in [0, 2]:
        print(f"Test 7 FAIL - action {filtered_result} not in allowed actions")
        all_tests_passed = False
    else:
        print("Test 7 PASS - allowed actions filter respected")

    # Test 8: training history records correctly
    history_tester = QLearningAgent()
    history_tester.save_episode_results(120.5, 300)
    history_tester.save_episode_results(95.0, 250)
    
    if len(history_tester.training_history["episode_rewards"]) != 2:
        print("Test 8 FAIL - training history should have 2 entries")
        all_tests_passed = False
    else:
        print("Test 8 PASS - training history records correctly")

    # Test 9: Q-table size tracks visited states
    table_size_tester = QLearningAgent(exploration_rate=1.0)
    test_states = [(10, 1, 0), (8, 2, 1), (10, 3, 2), (5, 4, 3)]
    
    for test_state in test_states:
        table_size_tester.update_q_value(test_state, 0, 5.0, test_state, is_episode_over=False)
    
    if table_size_tester.get_number_of_states_learned() != 4:
        print("Test 9 FAIL - should have learned 4 states")
        all_tests_passed = False
    else:
        print("Test 9 PASS - Q-table size tracks visited states")

    # Test 10: 10-stone state space compatibility
    stone_tester = QLearningAgent(exploration_rate=0.0)
    stone_tester.q_table[(10, 10, 4)] = np.array([1.0, 9.9, 3.0])
    selected = stone_tester.select_action((10, 10, 4))
    
    if selected != 1:
        print(f"Test 10 FAIL - expected action 1, got {selected}")
        all_tests_passed = False
    else:
        print("Test 10 PASS - handles 10-stone states correctly")

    print()
    if all_tests_passed:
        print("All 10 tests passed.")
    else:
        print("Some tests failed.")

    stone_tester.display_q_table(top_n = 3)
