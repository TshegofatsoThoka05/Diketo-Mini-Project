"""
DiketoEnvironment - Reinforcement Learning environment for the traditional Southern African game Diketo.
Actions: 0 = safe_pick (90% success, collects 1 stone) | 1 = risky_pick (60% success, collects 2 stones) | 2 = multi_pick (40% success, collects 3 stones)
"""

import random
import numpy as np


class DiketoEnvironment:
    """
    Diketo game as a sequential decision-making RL environment.

    State: (stones_remaining, current_round, score_bucket)
    Actions: 0 = safe_pick | 1 = risky_pick | 2 = multi_pick
    """

    # Action outcome tables - index matches action number
    ACTION_SUCCESS_PROBABILITY = [0.90, 0.60, 0.40]  # Chance of success for each action
    ACTION_STONES_COLLECTED    = [1,    2,    3   ]  # Stones collected on success
    ACTION_SUCCESS_REWARD      = [8,    14,   20  ]  # Score/reward change for a successful pick
    ACTION_FAILURE_PENALTY     = [-5,  -12,  -18  ]  # Score/reward penalty for dropping the ghoen
    ACTION_SCORE_GAIN          = ACTION_SUCCESS_REWARD.copy()
    ACTION_NAMES               = ["safe_pick", "risky_pick", "multi_pick"]

    # Game constants
    TOTAL_ROUNDS            = 10   # Number of rounds to win the game
    STONES_PER_ROUND        = 10   # Stones that must be collected each round
    GAME_WIN_BONUS          = 100  # Bonus reward for completing all rounds
    ROUND_COMPLETION_BONUS  = 25   # Bonus reward for finishing one round
    SCORE_BUCKET_DIVISOR    = 50   # Divides score to create score buckets (0-4)
    MAX_SCORE_BUCKET        = 4    # Highest possible score bucket value

    def __init__(self, rules_profile="standard"):
        self.rules_profile = rules_profile

        if rules_profile == "win_focused":
            self.apply_win_focused_rules()
        elif rules_profile != "standard":
            raise ValueError("rules_profile must be either 'standard' or 'win_focused'.")

        self.reset()

    def apply_win_focused_rules(self):
        """
        Use a survival-focused rule profile that makes full-game wins possible.

        The original standard profile is useful for showing risk. However, with
        10 rounds and 10 stones per round, a 90% safe-pick success rate still
        makes full completion extremely unlikely. This profile rewards survival
        and strongly discourages risky failures.
        """
        self.ACTION_SUCCESS_PROBABILITY = [0.99, 0.85, 0.70]
        self.ACTION_SUCCESS_REWARD = [10, 12, 14]
        self.ACTION_SCORE_GAIN = self.ACTION_SUCCESS_REWARD.copy()
        self.ACTION_FAILURE_PENALTY = [-8, -20, -35]
        self.ROUND_COMPLETION_BONUS = 80
        self.GAME_WIN_BONUS = 1000

    # ------------------------------------------------------------------
    # Core Reinforcement Learning Interface
    # ------------------------------------------------------------------

    def reset(self):
        """Reset environment to start of game. Returns initial state tuple."""
        self.stones_remaining = self.STONES_PER_ROUND
        self.current_score = 0
        self.current_round_number = 1
        self.total_successful_picks = 0
        self.total_failures = 0
        self.is_game_over = False
        return self._get_current_state()

    def step(self, chosen_action):
        """
        Execute an action and update the environment state.
        
        Args:
            chosen_action: 0 (safe_pick), 1 (risky_pick), or 2 (multi_pick)
            
        Returns:
            next_state: Tuple of (stones_remaining, current_round, score_bucket)
            reward: Numerical feedback for the agent
            done: True if game has ended, False otherwise
        """
        # Build list of valid action indices using a loop
        valid_actions = []
        for action_index in range(len(self.ACTION_NAMES)):
            valid_actions.append(action_index)

        # Check if the chosen action is valid
        action_is_valid = False
        for valid_action in valid_actions:
            if chosen_action == valid_action:
                action_is_valid = True

        if not action_is_valid:
            raise ValueError(
                f"Invalid action {chosen_action}. "
                f"Must be one of {valid_actions}."
            )

        # If game already ended, return current state with no reward
        if self.is_game_over:
            return self._get_current_state(), 0, True

        # Get the parameters for the chosen action
        action_params = self._get_action_parameters(chosen_action)

        success_probability = action_params["success_probability"]
        stones_to_collect   = action_params["stones_to_collect"]
        reward_for_success  = action_params["reward_for_success"]
        penalty_for_failure = action_params["penalty_for_failure"]
        points_to_add       = action_params["points_to_add"]

        # Simulate the stone pick attempt
        random_number = random.random()

        if random_number < success_probability:
            # SUCCESS - Player collected stones without dropping the ghoen
            
            # Prevent stones from going negative (cannot collect more than available)
            if self.stones_remaining >= stones_to_collect:
                self.stones_remaining = self.stones_remaining - stones_to_collect
            else:
                self.stones_remaining = 0

            # Update game statistics
            self.current_score = self.current_score + points_to_add
            self.total_successful_picks = self.total_successful_picks + stones_to_collect
            step_reward = reward_for_success

        else:
            # FAILURE - Player dropped the ghoen, turn ends immediately
            self.total_failures = self.total_failures + 1
            self.current_score = self.current_score + penalty_for_failure
            self.is_game_over = True
            return self._get_current_state(), penalty_for_failure, True

        # Check if all stones in the current round have been collected
        if self.stones_remaining <= 0:
            self.current_round_number = self.current_round_number + 1
            self.stones_remaining = self.STONES_PER_ROUND
            step_reward = step_reward + self.ROUND_COMPLETION_BONUS

            # Check if all rounds have been completed (player won the game)
            if self.current_round_number > self.TOTAL_ROUNDS:
                step_reward = step_reward + self.GAME_WIN_BONUS
                self.is_game_over = True
                return self._get_current_state(), step_reward, True

        return self._get_current_state(), step_reward, self.is_game_over

    # ------------------------------------------------------------------
    # State Representation
    # ------------------------------------------------------------------

    def _get_current_state(self):
        """
        Return state tuple: (stones_remaining, current_round, score_bucket).
        
        The score_bucket is computed by iterating through possible bucket levels
        and selecting the highest bucket whose threshold the current score meets.
        """
        raw_bucket = self.current_score // self.SCORE_BUCKET_DIVISOR
        score_bucket = 0

        # Loop through bucket levels to find the correct one
        for bucket_level in range(self.MAX_SCORE_BUCKET + 1):
            if raw_bucket >= bucket_level:
                score_bucket = bucket_level

        return (self.stones_remaining, self.current_round_number, score_bucket)

    # ------------------------------------------------------------------
    # Helper Methods
    # ------------------------------------------------------------------

    def _get_action_parameters(self, chosen_action):
        """
        Return a dictionary of outcome parameters for the chosen action.
        
        Uses a loop to find the matching action index and builds the result dictionary.
        """
        result = None

        # Iterate through all actions to find matching index
        for action_index in range(len(self.ACTION_NAMES)):
            if action_index == chosen_action:
                result = {
                    "success_probability": self.ACTION_SUCCESS_PROBABILITY[action_index],
                    "stones_to_collect": self.ACTION_STONES_COLLECTED[action_index],
                    "reward_for_success": self.ACTION_SUCCESS_REWARD[action_index],
                    "penalty_for_failure": self.ACTION_FAILURE_PENALTY[action_index],
                    "points_to_add": self.ACTION_SCORE_GAIN[action_index],
                }

        if result is None:
            raise ValueError(f"No parameters found for action {chosen_action}.")

        return result

    def get_action_name(self, action_index):
        """
        Return the human-readable name for an action index.
        
        Uses a loop to find the matching action and returns the corresponding name.
        """
        action_name = "unknown_action"

        # Iterate through actions to find matching index
        for index in range(len(self.ACTION_NAMES)):
            if index == action_index:
                action_name = self.ACTION_NAMES[index]

        return action_name

    def get_current_score(self):
        """Return the current game score."""
        return self.current_score

    def get_game_statistics(self):
        """Return a dictionary of current game statistics for analysis."""
        return {
            "successful_picks": self.total_successful_picks,
            "failures": self.total_failures,
            "score": self.current_score,
            "round": self.current_round_number,
            "game_over": self.is_game_over,
        }

    def display_game_state(self):
        """Print a human-readable snapshot of the current game state."""
        if self.is_game_over:
            game_status = "COMPLETE"
        else:
            game_status = "in progress"

        print(
            f"[Diketo] Round {self.current_round_number}/{self.TOTAL_ROUNDS} | "
            f"Stones Left: {self.stones_remaining} | "
            f"Score: {self.current_score} | "
            f"Successful Picks: {self.total_successful_picks} | "
            f"Failures: {self.total_failures} | "
            f"Status: {game_status}"
        )


# ======================================================================
# Smoke Tests - Verify environment correctness
# ======================================================================

if __name__ == "__main__":
    print("=== Diketo Environment Smoke Test (10 stones) ===\n")

    game_env = DiketoEnvironment()
    all_passed = True

    # Test 1: Verify reset returns correct initial state
    current_state = game_env.reset()

    if len(current_state) != 3:
        print("Test 1 FAIL — state must be a 3-tuple")
        all_passed = False
    elif current_state != (10, 1, 0):
        print(f"Test 1 FAIL — unexpected initial state: {current_state}")
        all_passed = False
    else:
        print("Test 1 PASS — reset() returns correct initial state (10, 1, 0)")

    # Test 2: Verify stones never go negative when picking more than available
    game_env.reset()
    game_env.stones_remaining = 1
    DiketoEnvironment.ACTION_SUCCESS_PROBABILITY = [1.0, 1.0, 1.0]
    game_env.step(2)  # multi_pick tries to collect 3 stones
    DiketoEnvironment.ACTION_SUCCESS_PROBABILITY = [0.90, 0.60, 0.40]

    if game_env.stones_remaining < 0:
        print("Test 2 FAIL — stones went negative")
        all_passed = False
    else:
        print("Test 2 PASS — stones_remaining never goes negative")

    # Test 3: Verify failure returns immediate penalty without round bonus
    game_env.reset()
    game_env.stones_remaining = 0
    DiketoEnvironment.ACTION_SUCCESS_PROBABILITY = [0.0, 0.0, 0.0]
    resulting_state, step_reward, is_done = game_env.step(0)
    DiketoEnvironment.ACTION_SUCCESS_PROBABILITY = [0.90, 0.60, 0.40]

    expected_failure_penalty = game_env.ACTION_FAILURE_PENALTY[0]

    if step_reward != expected_failure_penalty:
        print(f"Test 3 FAIL — expected {expected_failure_penalty} on failure, got {step_reward}")
        all_passed = False
    elif not is_done:
        print("Test 3 FAIL — game should be done after failure")
        all_passed = False
    elif game_env.get_current_score() != expected_failure_penalty:
        print("Test 3 FAIL — failure from zero score should apply the negative score signal")
        all_passed = False
    else:
        print("Test 3 PASS — failure penalty applies without round-bonus leakage")

    # Test 4: Verify score bucket calculation and capping
    game_env.reset()
    game_env.current_score = 60
    state_at_60 = game_env._get_current_state()

    game_env.current_score = 250
    state_at_250 = game_env._get_current_state()

    bucket_wrong = False
    if state_at_60[2] != 1:
        print(f"Test 4 FAIL — score 60 should give bucket 1, got {state_at_60[2]}")
        bucket_wrong = True
        all_passed = False

    if state_at_250[2] != 4:
        print(f"Test 4 FAIL — score 250 should cap at bucket 4, got {state_at_250[2]}")
        bucket_wrong = True
        all_passed = False

    if not bucket_wrong:
        print("Test 4 PASS — score bucket correct and capped at 4")

    # Test 5: Verify full random episode runs without crashing
    game_env.reset()
    total_steps = 0

    while not game_env.is_game_over and total_steps < 2000:
        random_action = random.randint(0, 2)
        resulting_state, step_reward, is_done = game_env.step(random_action)
        total_steps = total_steps + 1

    print(f"Test 5 PASS — full episode ran without crash ({total_steps} steps)")

    # Test 6: Verify invalid action raises ValueError
    error_raised = False
    game_env.reset()

    try:
        game_env.step(99)
    except ValueError:
        error_raised = True

    if error_raised:
        print("Test 6 PASS — invalid action raises ValueError")
    else:
        print("Test 6 FAIL — no error raised for invalid action")
        all_passed = False

    # Test 7: Verify get_action_name returns correct names for all actions
    name_errors = []

    for test_index in range(len(DiketoEnvironment.ACTION_NAMES)):
        returned_name = game_env.get_action_name(test_index)
        expected_name = DiketoEnvironment.ACTION_NAMES[test_index]
        if returned_name != expected_name:
            name_errors.append(
                f"action {test_index}: expected '{expected_name}', got '{returned_name}'"
            )

    # Also test unknown action returns default value
    unknown_name = game_env.get_action_name(99)
    if unknown_name != "unknown_action":
        name_errors.append(f"action 99: expected 'unknown_action', got '{unknown_name}'")

    if len(name_errors) == 0:
        print("Test 7 PASS — get_action_name returns correct names for all actions")
    else:
        for error_message in name_errors:
            print(f"Test 7 FAIL — {error_message}")
        all_passed = False

    # Display final statistics
    print("\nFinal Game Statistics:")
    stats = game_env.get_game_statistics()
    for stat_name, stat_value in stats.items():
        print(f"  {stat_name}: {stat_value}")

    game_env.display_game_state()

    print()
    if all_passed:
        print("All tests passed.")
    else:
        print("Some tests failed — review output above.")
