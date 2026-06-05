"""
PyQt5 visual demo for the Diketo Q-learning project.

Run:
    py pyqt_demo.py

This interface is designed for presentation: it shows the stones, action
probabilities, rewards, penalties, Human vs AI mode, and AI vs AI mode.
"""

import sys

from PyQt5.QtCore import Qt, QTimer
from PyQt5.QtGui import QColor, QFont, QPainter, QPen, QBrush
from PyQt5.QtWidgets import (
    QApplication,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from environment import DiketoEnvironment
from train import load_trained_agent


class DiketoBoard(QWidget):
    """
    Draw the Diketo pit, ghoen, and remaining stones.
    """

    def __init__(self, parent=None):
        super().__init__(parent)
        self.environment = None
        self.player_environments = None
        self.active_player = "Human"
        self.last_reward = None
        self.setMinimumSize(820, 430)

    def update_board(self, environment, active_player, last_reward, player_environments=None):
        """
        Store the latest game state and repaint the board.
        """
        self.environment = environment
        self.player_environments = player_environments
        self.active_player = active_player
        self.last_reward = last_reward
        self.update()

    def paintEvent(self, event):
        """
        Draw all board elements.
        """
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)

        # Warm background gives the board a game-table feeling.
        painter.fillRect(self.rect(), QColor("#f4ead7"))

        if self.environment is None:
            return

        self.draw_header(painter)
        self.draw_pit_and_ghoen(painter)
        self.draw_stones(painter)
        self.draw_reward_badge(painter)

    def draw_header(self, painter):
        """
        Draw the current player label at the top of the board.
        """
        painter.setPen(QColor("#2f2417"))
        painter.setFont(QFont("Arial", 16, QFont.Bold))
        if self.player_environments is None:
            header_text = f"Showing: {self.active_player}"
        else:
            header_text = f"Turn: {self.active_player} | Both players' stones shown"

        painter.drawText(0, 22, self.width(), 32, Qt.AlignCenter, header_text)

    def draw_pit_and_ghoen(self, painter):
        """
        Draw the pit and tossing stone.
        """
        painter.setPen(QPen(QColor("#7b5a2b"), 4))
        painter.setBrush(QBrush(QColor("#d4b36d")))
        painter.drawEllipse(310, 105, 200, 150)

        painter.setPen(QColor("#4e3717"))
        painter.setFont(QFont("Arial", 20, QFont.Bold))
        painter.drawText(310, 105, 200, 150, Qt.AlignCenter, "Diketo\nPit")

        painter.setPen(QPen(QColor("#263445"), 3))
        painter.setBrush(QBrush(QColor("#667993")))
        painter.drawEllipse(385, 50, 54, 54)

        painter.setPen(QColor("white"))
        painter.setFont(QFont("Arial", 16, QFont.Bold))
        painter.drawText(385, 50, 54, 54, Qt.AlignCenter, "G")

    def draw_stones(self, painter):
        """
        Draw one stone for each remaining stone in the current round.
        """
        if self.player_environments is not None:
            self.draw_versus_stones(painter)
            return

        stones_left = self.environment.stones_remaining
        start_x = 120
        start_y = 315
        gap_x = 58
        gap_y = 46
        radius = 15

        painter.setPen(QPen(QColor("#24542f"), 2))
        painter.setBrush(QBrush(QColor("#4f9b62")))

        for stone_index in range(stones_left):
            row = stone_index // 10
            column = stone_index % 10
            center_x = start_x + (column * gap_x)
            center_y = start_y + (row * gap_y)
            painter.drawEllipse(center_x - radius, center_y - radius, radius * 2, radius * 2)

    def draw_versus_stones(self, painter):
        """
        Draw each versus player's remaining stones so both boards visibly change.
        """
        if "Human" in self.player_environments and "AI" in self.player_environments:
            player_names = ["Human", "AI"]
        else:
            player_names = ["AI 1", "AI 2"]

        panel_width = 315
        panel_height = 104
        panel_y = 286
        start_positions = [72, 442]
        radius = 12
        gap = 28

        for player_index in range(len(player_names)):
            player_name = player_names[player_index]
            player_environment = self.player_environments[player_name]
            panel_x = start_positions[player_index]

            if player_name == self.active_player:
                border_color = QColor("#0f766e")
                label_color = QColor("#0f766e")
            else:
                border_color = QColor("#a56b16")
                label_color = QColor("#2f2417")

            painter.setPen(QPen(border_color, 3))
            painter.setBrush(QBrush(QColor("#fff7ed")))
            painter.drawRoundedRect(panel_x - 20, panel_y - 42, panel_width, panel_height, 10, 10)

            painter.setPen(label_color)
            painter.setFont(QFont("Arial", 12, QFont.Bold))
            label = (
                f"{player_name}: R{player_environment.current_round_number}/"
                f"{player_environment.TOTAL_ROUNDS}, "
                f"{player_environment.stones_remaining} stones"
            )
            painter.drawText(panel_x - 12, panel_y - 32, panel_width - 16, 24, Qt.AlignCenter, label)

            for stone_index in range(player_environment.STONES_PER_ROUND):
                center_x = panel_x + (stone_index * gap)
                center_y = panel_y + 20

                if stone_index < player_environment.stones_remaining:
                    painter.setPen(QPen(QColor("#24542f"), 2))
                    painter.setBrush(QBrush(QColor("#4f9b62")))
                else:
                    painter.setPen(QPen(QColor("#b8a47f"), 2))
                    painter.setBrush(QBrush(QColor("#e7d8b8")))

                painter.drawEllipse(center_x - radius, center_y - radius, radius * 2, radius * 2)

    def draw_reward_badge(self, painter):
        """
        Draw the last reward or penalty as a badge on the board.
        """
        if self.last_reward is None:
            return

        if self.last_reward < 0:
            badge_color = QColor("#b42318")
            reward_text = f"Penalty {self.last_reward}"
        else:
            badge_color = QColor("#087443")
            reward_text = f"Reward +{self.last_reward}"

        painter.setPen(Qt.NoPen)
        painter.setBrush(QBrush(badge_color))
        painter.drawRoundedRect(610, 48, 150, 44, 12, 12)

        painter.setPen(QColor("white"))
        painter.setFont(QFont("Arial", 13, QFont.Bold))
        painter.drawText(610, 48, 150, 44, Qt.AlignCenter, reward_text)


class DiketoPyQtDemo(QMainWindow):
    """
    Main PyQt5 window for the Diketo visual demonstration.
    """

    def __init__(self):
        super().__init__()
        self.setWindowTitle("Diketo Q-Learning Visual Demo")
        self.setMinimumSize(1100, 760)

        self.trained_agent = self.load_agent_if_available()
        self.rules_profile = self.get_rules_profile_from_agent()
        self.demo_mode = "Solo"
        self.active_player = "Human"
        self.last_reward = None
        self.player_last_rewards = {}
        self.auto_play_is_running = False
        self.ai_response_pending = False
        self.match_result_shown = False

        self.game_environment = DiketoEnvironment(rules_profile=self.rules_profile)
        self.player_environments = {}

        self.build_interface()
        self.reset_game()

    def load_agent_if_available(self):
        """
        Load the trained Q-learning agent if it exists.
        """
        try:
            return load_trained_agent()
        except FileNotFoundError:
            return None

    def get_rules_profile_from_agent(self):
        """
        Use the declared environment rewards in the visual demo.
        """
        return "standard"

    def build_interface(self):
        """
        Build the full PyQt5 layout.
        """
        central_widget = QWidget()
        self.setCentralWidget(central_widget)

        main_layout = QVBoxLayout()
        main_layout.setContentsMargins(18, 18, 18, 18)
        main_layout.setSpacing(12)
        central_widget.setLayout(main_layout)

        title = QLabel("Diketo Q-Learning Demonstration")
        title.setObjectName("Title")
        title.setAlignment(Qt.AlignCenter)
        main_layout.addWidget(title)

        self.status_label = QLabel("")
        self.status_label.setObjectName("Status")
        self.status_label.setAlignment(Qt.AlignCenter)
        main_layout.addWidget(self.status_label)

        content_layout = QHBoxLayout()
        content_layout.setSpacing(14)
        main_layout.addLayout(content_layout)

        self.board = DiketoBoard()
        self.board.setObjectName("Board")
        content_layout.addWidget(self.board, stretch=3)

        side_panel = self.build_side_panel()
        content_layout.addWidget(side_panel, stretch=1)

        self.message_label = QLabel("")
        self.message_label.setObjectName("Message")
        self.message_label.setWordWrap(True)
        main_layout.addWidget(self.message_label)

        self.apply_styles()

    def build_side_panel(self):
        """
        Build the mode, action, and reward-information panel.
        """
        panel = QFrame()
        panel.setObjectName("Panel")
        panel_layout = QVBoxLayout()
        panel_layout.setSpacing(10)
        panel.setLayout(panel_layout)

        panel_layout.addWidget(self.make_section_title("Modes"))

        self.solo_button = QPushButton("Solo Demo")
        self.human_ai_button = QPushButton("Human vs AI")
        self.ai_ai_button = QPushButton("AI vs AI")

        self.solo_button.clicked.connect(lambda: self.set_demo_mode("Solo"))
        self.human_ai_button.clicked.connect(lambda: self.set_demo_mode("Human vs AI"))
        self.ai_ai_button.clicked.connect(lambda: self.set_demo_mode("AI vs AI"))

        panel_layout.addWidget(self.solo_button)
        panel_layout.addWidget(self.human_ai_button)
        panel_layout.addWidget(self.ai_ai_button)

        panel_layout.addWidget(self.make_section_title("Actions"))

        self.safe_button = QPushButton(self.get_action_button_text(0))
        self.risky_button = QPushButton(self.get_action_button_text(1))
        self.multi_button = QPushButton(self.get_action_button_text(2))

        self.safe_button.clicked.connect(lambda: self.perform_action(0, self.active_player))
        self.risky_button.clicked.connect(lambda: self.perform_action(1, self.active_player))
        self.multi_button.clicked.connect(lambda: self.perform_action(2, self.active_player))

        panel_layout.addWidget(self.safe_button)
        panel_layout.addWidget(self.risky_button)
        panel_layout.addWidget(self.multi_button)

        panel_layout.addWidget(self.make_section_title("AI Controls"))

        self.ai_step_button = QPushButton("AI Step")
        self.auto_button = QPushButton("Auto AI Play")
        self.reset_button = QPushButton("Reset Game")
        self.rules_button = QPushButton("Rules / Model")

        self.ai_step_button.clicked.connect(self.perform_ai_step)
        self.auto_button.clicked.connect(self.toggle_auto_play)
        self.reset_button.clicked.connect(self.reset_game)
        self.rules_button.clicked.connect(self.show_rules_summary)

        panel_layout.addWidget(self.ai_step_button)
        panel_layout.addWidget(self.auto_button)
        panel_layout.addWidget(self.reset_button)
        panel_layout.addWidget(self.rules_button)

        panel_layout.addWidget(self.make_section_title("Reward Guide"))
        reward_frame = QFrame()
        reward_frame.setObjectName("RewardGuide")
        reward_frame.setMinimumHeight(220)
        self.reward_grid = QGridLayout()
        self.reward_grid.setContentsMargins(10, 10, 10, 10)
        self.reward_grid.setHorizontalSpacing(8)
        self.reward_grid.setVerticalSpacing(8)
        reward_frame.setLayout(self.reward_grid)
        panel_layout.addWidget(reward_frame)
        self.build_reward_guide()

        panel_layout.addStretch()
        return panel

    def make_section_title(self, text):
        """
        Create a reusable side-panel heading.
        """
        label = QLabel(text)
        label.setObjectName("SectionTitle")
        return label

    def get_action_button_text(self, action_index):
        """
        Build button text showing only action name and number of stones.
        Not all caps - properly capitalized action names.
        """
        environment = DiketoEnvironment(rules_profile=self.rules_profile)
        action_name = environment.ACTION_NAMES[action_index]
        stones = environment.ACTION_STONES_COLLECTED[action_index]
        
        display_name = self.format_action_name(action_name)
        
        return f"{display_name}\n{stones} stone(s)"

    def format_action_name(self, action_name):
        """
        Convert environment action names into labels used by the demo.
        """
        if action_name == "safe_pick":
            return "Safe Pick"
        elif action_name == "risky_pick":
            return "Risky Pick"

        return "Multi Pick"

    def build_reward_guide(self):
        """
        Show action rewards, penalties, and completion bonuses.
        """
        environment = DiketoEnvironment(rules_profile=self.rules_profile)
        headers = ["Rule", "Reward", "Failure"]

        for column_index in range(len(headers)):
            label = QLabel(headers[column_index])
            label.setObjectName("RewardHeader")
            label.setAlignment(Qt.AlignCenter)
            self.reward_grid.addWidget(label, 0, column_index)

        for action_index in range(len(environment.ACTION_NAMES)):
            action_name = environment.ACTION_NAMES[action_index]
            success_reward = environment.ACTION_SUCCESS_REWARD[action_index]
            failure_penalty = environment.ACTION_FAILURE_PENALTY[action_index]

            display_name = self.format_action_name(action_name)

            action_label = QLabel(display_name)
            if success_reward > 0:
                reward_text = f"+{success_reward}"
                reward_style = "Success"
            elif success_reward < 0:
                reward_text = str(success_reward)
                reward_style = "Penalty"
            else:
                reward_text = "0"
                reward_style = "Neutral"

            success_label = QLabel(reward_text)
            success_label.setObjectName(reward_style)

            penalty_label = QLabel(str(failure_penalty))
            penalty_label.setObjectName("Penalty")

            action_label.setObjectName("RewardAction")
            action_label.setAlignment(Qt.AlignLeft | Qt.AlignVCenter)
            success_label.setAlignment(Qt.AlignCenter)
            penalty_label.setAlignment(Qt.AlignCenter)

            row_index = action_index + 1
            self.reward_grid.addWidget(action_label, row_index, 0)
            self.reward_grid.addWidget(success_label, row_index, 1)
            self.reward_grid.addWidget(penalty_label, row_index, 2)

        profile_row = len(environment.ACTION_NAMES) + 1
        self.add_reward_guide_row(profile_row, "Profile", self.rules_profile, "")
        self.add_reward_guide_row(
            profile_row + 1,
            "Round Bonus",
            self.format_reward_value(environment.ROUND_COMPLETION_BONUS),
            "",
        )
        self.add_reward_guide_row(
            profile_row + 2,
            "Game Win",
            self.format_reward_value(environment.GAME_WIN_BONUS),
            "",
        )

        self.reward_grid.setColumnStretch(0, 3)
        self.reward_grid.setColumnStretch(1, 2)
        self.reward_grid.setColumnStretch(2, 2)

    def format_reward_value(self, reward_value):
        """
        Format rewards with an explicit plus sign for positive values.
        """
        if reward_value > 0:
            return f"+{reward_value}"
        return str(reward_value)

    def add_reward_guide_row(self, row_index, rule_text, reward_text, failure_text):
        """
        Add a non-action rule row to the reward guide.
        """
        rule_label = QLabel(rule_text)
        reward_label = QLabel(reward_text)
        failure_label = QLabel(failure_text)

        rule_label.setObjectName("RewardAction")
        if isinstance(reward_text, str) and reward_text.startswith("+"):
            reward_label.setObjectName("Success")
        else:
            reward_label.setObjectName("Neutral")
        failure_label.setObjectName("Neutral")

        rule_label.setAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        reward_label.setAlignment(Qt.AlignCenter)
        failure_label.setAlignment(Qt.AlignCenter)

        self.reward_grid.addWidget(rule_label, row_index, 0)
        self.reward_grid.addWidget(reward_label, row_index, 1)
        self.reward_grid.addWidget(failure_label, row_index, 2)

    def apply_styles(self):
        """
        Apply a polished visual style using Qt style sheets.
        Button sizes match reference code (padding: 10px, no min-height constraint).
        """
        self.setStyleSheet(
            """
            QMainWindow {
                background: #1f2933;
            }
            QLabel#Title {
                color: #f7f3e8;
                font-size: 28px;
                font-weight: 800;
                padding: 6px;
            }
            QLabel#Status {
                color: #e9d8a6;
                font-size: 15px;
                font-weight: 600;
            }
            QLabel#Message {
                background: #fff7ed;
                color: #2f2417;
                border: 2px solid #d6a85f;
                border-radius: 10px;
                padding: 12px;
                font-size: 15px;
                font-weight: 600;
            }
            QFrame#Panel {
                background: #fffaf0;
                border: 2px solid #d6a85f;
                border-radius: 14px;
                padding: 10px;
            }
            QFrame#RewardGuide {
                background: #fff3cf;
                border: 2px solid #b7791f;
                border-radius: 8px;
            }
            QLabel#SectionTitle {
                color: #7c2d12;
                font-size: 16px;
                font-weight: 800;
                padding-top: 8px;
            }
            /* BUTTONS - Same sizes as reference code (padding: 10px, no min-height) */
            QPushButton {
                background: #008080;
                color: white;
                border: none;
                border-radius: 8px;
                padding: 10px;
                font-size: 13px;
                font-weight: 700;
            }
            QPushButton:hover {
                background: #00a0a0;
            }
            QPushButton:disabled {
                background: #5a8a8a;
                color: #d0e0e0;
            }
            QLabel#RewardHeader {
                background: #7c2d12;
                color: #fffaf0;
                font-weight: 800;
                border-radius: 4px;
                padding: 5px;
            }
            QLabel#RewardAction {
                color: #2f2417;
                font-weight: 700;
                padding: 4px;
            }
            QLabel#Success {
                background: #dcfce7;
                color: #087443;
                font-weight: 800;
                border-radius: 4px;
                padding: 4px;
            }
            QLabel#Neutral {
                background: #f1f5f9;
                color: #475569;
                font-weight: 800;
                border-radius: 4px;
                padding: 4px;
            }
            QLabel#Penalty {
                background: #fee2e2;
                color: #b42318;
                font-weight: 800;
                border-radius: 4px;
                padding: 4px;
            }
            """
        )

    def set_demo_mode(self, demo_mode):
        """
        Change between solo, Human vs AI, and AI vs AI.
        """
        self.demo_mode = demo_mode
        self.reset_game()

    def reset_game(self):
        """
        Reset every environment and begin the selected mode.
        """
        self.game_environment = DiketoEnvironment(rules_profile=self.rules_profile)
        self.player_environments = {
            "Human": DiketoEnvironment(rules_profile=self.rules_profile),
            "AI": DiketoEnvironment(rules_profile=self.rules_profile),
            "AI 1": DiketoEnvironment(rules_profile=self.rules_profile),
            "AI 2": DiketoEnvironment(rules_profile=self.rules_profile),
        }
        self.player_last_rewards = {
            "Human": None,
            "AI": None,
            "AI 1": None,
            "AI 2": None,
        }

        if self.demo_mode == "AI vs AI":
            self.active_player = "AI 1"
            self.last_message = "AI vs AI mode ready. Press Auto AI Play to watch both agents."
        elif self.demo_mode == "Human vs AI":
            self.active_player = "Human"
            self.last_message = "Human vs AI mode ready. Human plays first, then AI responds."
        else:
            self.active_player = "Human"
            self.last_message = "Solo mode ready. Choose an action or use AI Step."

        self.last_reward = None
        self.auto_play_is_running = False
        self.ai_response_pending = False
        self.match_result_shown = False
        self.auto_button.setText("Auto AI Play")
        self.update_display()

    def get_active_environment(self):
        """
        Return the environment currently being shown.
        """
        if self.demo_mode == "Solo":
            return self.game_environment

        return self.player_environments[self.active_player]

    def perform_action(self, action_index, actor_name):
        """
        Apply an action, show reward/penalty feedback, and advance turns.
        """
        if self.demo_mode == "Human vs AI" and actor_name == "Human" and self.active_player != "Human":
            self.last_message = "Wait for the AI response before playing again."
            self.update_display()
            return

        active_environment = self.get_active_environment()

        if active_environment.is_game_over == True:
            self.last_message = "This attempt is over. Reset the game to continue."
            self.update_display()
            return

        stones_before = active_environment.stones_remaining
        score_before = active_environment.get_current_score()
        action_name = active_environment.get_action_name(action_index)
        
        # Format action name for display
        if action_name == "safe_pick":
            display_action = "Safe Pick"
        elif action_name == "risky_pick":
            display_action = "Risky Pick"
        else:
            display_action = "Multi Pick"
            
        next_state, reward, is_done = active_environment.step(action_index)
        stones_after = active_environment.stones_remaining
        score_after = active_environment.get_current_score()
        self.last_reward = reward
        if actor_name in self.player_last_rewards:
            self.player_last_rewards[actor_name] = reward

        stones_removed = stones_before - stones_after
        if stones_removed < 0:
            stones_removed = active_environment.ACTION_STONES_COLLECTED[action_index]

        if reward < 0 and is_done == True and active_environment.total_failures > 0:
            result_text = (
                f"{actor_name} chose {display_action} and dropped the ghoen. "
                f"Penalty applied: {reward} points. Score {score_before} -> {score_after}."
            )
        elif reward < 0:
            result_text = (
                f"{actor_name} chose {display_action}, collected {stones_removed} stone(s), "
                f"and received {reward} reward. Score {score_before} -> {score_after}."
            )
        elif is_done == True and active_environment.current_round_number > active_environment.TOTAL_ROUNDS:
            result_text = (
                f"{actor_name} chose {display_action}, completed all 10 rounds, "
                f"and earned +{reward} reward. Score {score_before} -> {score_after}."
            )
        elif stones_after == active_environment.STONES_PER_ROUND and stones_before <= active_environment.ACTION_STONES_COLLECTED[action_index]:
            result_text = (
                f"{actor_name} chose {display_action}, completed the round, "
                f"and earned +{reward} reward. Score {score_before} -> {score_after}."
            )
        else:
            result_text = (
                f"{actor_name} chose {display_action}, collected {stones_removed} stone(s), "
                f"and earned +{reward} reward. Score {score_before} -> {score_after}."
            )

        self.last_message = result_text
        self.advance_turn_after_action(actor_name)
        self.update_display()

    def perform_ai_step(self):
        """
        Let the trained agent take one visible turn.
        """
        if self.demo_mode == "Human vs AI" and self.active_player != "AI":
            self.ai_response_pending = False
            self.update_display()
            return

        if self.trained_agent is None:
            self.ai_response_pending = False
            QMessageBox.information(self, "No trained agent", "Run 'py train.py' first.")
            self.update_display()
            return

        active_environment = self.get_active_environment()
        if active_environment.is_game_over == True:
            self.advance_turn_after_action(self.active_player)
            if self.is_match_finished() == False:
                self.last_message = "Switching to the next AI player..."
            else:
                self.last_message = self.get_match_result_text()
            self.update_display()
            return

        current_state = active_environment._get_current_state()
        action_index = self.trained_agent.get_greedy_action(current_state)
        self.perform_action(action_index, self.active_player)
        self.ai_response_pending = False
        self.update_display()

        if (
            self.demo_mode == "Human vs AI"
            and self.player_environments["Human"].is_game_over == True
            and self.player_environments["AI"].is_game_over == False
        ):
            self.ai_response_pending = True
            self.last_message = self.last_message + " AI continues its attempt..."
            self.update_display()
            QTimer.singleShot(900, self.perform_ai_step)

    def advance_turn_after_action(self, actor_name):
        """
        Move to the next player and make Human vs AI visibly respond.
        """
        if self.demo_mode == "Solo":
            return

        if self.is_match_finished() == True:
            self.last_message = self.last_message + " " + self.get_match_result_text()
            return

        if self.demo_mode == "Human vs AI":
            if actor_name == "Human" and self.player_environments["AI"].is_game_over == False:
                self.active_player = "AI"
                self.ai_response_pending = True
                self.last_message = self.last_message + " AI is thinking..."
                self.update_display()
                QTimer.singleShot(900, self.perform_ai_step)
            elif self.player_environments["Human"].is_game_over == False:
                self.active_player = "Human"
            elif self.player_environments["AI"].is_game_over == False:
                self.active_player = "AI"
                self.ai_response_pending = True
            else:
                self.active_player = "AI"

        elif self.demo_mode == "AI vs AI":
            if actor_name == "AI 1" and self.player_environments["AI 2"].is_game_over == False:
                self.active_player = "AI 2"
            elif actor_name == "AI 2" and self.player_environments["AI 1"].is_game_over == False:
                self.active_player = "AI 1"
            elif self.player_environments["AI 1"].is_game_over == False:
                self.active_player = "AI 1"
            elif self.player_environments["AI 2"].is_game_over == False:
                self.active_player = "AI 2"

    def toggle_auto_play(self):
        """
        Start or stop automatic AI play.
        """
        if self.trained_agent is None:
            QMessageBox.information(self, "No trained agent", "Run 'py train.py' first.")
            return

        if self.is_match_finished() == True:
            self.last_message = "Reset the game before starting auto play."
            self.update_display()
            return

        self.auto_play_is_running = not self.auto_play_is_running

        if self.auto_play_is_running == True:
            self.auto_button.setText("Stop Auto Play")
            self.run_auto_play_step()
        else:
            self.auto_button.setText("Auto AI Play")

    def run_auto_play_step(self):
        """
        Continue AI turns until stopped or finished.
        """
        if self.auto_play_is_running == False:
            return

        if self.is_match_finished() == True:
            self.auto_play_is_running = False
            self.auto_button.setText("Auto AI Play")
            return

        self.perform_ai_step()
        QTimer.singleShot(850, self.run_auto_play_step)

    def is_match_finished(self):
        """
        Determine whether the current mode is complete.
        """
        if self.demo_mode == "Solo":
            return self.game_environment.is_game_over

        if self.demo_mode == "Human vs AI":
            return (
                self.player_environments["Human"].is_game_over == True
                and self.player_environments["AI"].is_game_over == True
            )

        return (
            self.player_environments["AI 1"].is_game_over == True
            and self.player_environments["AI 2"].is_game_over == True
        )

    def get_match_result_text(self):
        """
        Compare scores and return a readable result.
        """
        if self.demo_mode == "Human vs AI":
            first_player = "Human"
            second_player = "AI"
        elif self.demo_mode == "AI vs AI":
            first_player = "AI 1"
            second_player = "AI 2"
        else:
            return ""

        first_score = self.player_environments[first_player].get_current_score()
        second_score = self.player_environments[second_player].get_current_score()

        if first_score > second_score:
            return f"Match result: {first_player} wins {first_score} to {second_score}."
        elif second_score > first_score:
            return f"Match result: {second_player} wins {second_score} to {first_score}."
        else:
            return f"Match result: draw at {first_score} points each."

    def update_display(self):
        """
        Refresh text, buttons, and the painted board.
        """
        active_environment = self.get_active_environment()
        stats = active_environment.get_game_statistics()
        visible_reward = self.get_visible_last_reward()

        self.status_label.setText(self.build_status_text(stats, active_environment))
        self.message_label.setText(self.last_message)
        board_player_environments = None
        if self.demo_mode != "Solo":
            board_player_environments = self.get_visible_player_environments()

        self.board.update_board(
            active_environment,
            self.active_player,
            visible_reward,
            board_player_environments,
        )
        self.update_button_states()
        self.show_match_result_popup_if_needed()

    def get_visible_player_environments(self):
        """
        Return only the two environments relevant to the current versus mode.
        """
        if self.demo_mode == "Human vs AI":
            return {
                "Human": self.player_environments["Human"],
                "AI": self.player_environments["AI"],
            }

        return {
            "AI 1": self.player_environments["AI 1"],
            "AI 2": self.player_environments["AI 2"],
        }

    def get_visible_last_reward(self):
        """
        Return the reward badge for the player currently shown on the board.
        """
        if self.demo_mode == "Solo":
            return self.last_reward

        return self.player_last_rewards.get(self.active_player)

    def build_status_text(self, stats, active_environment):
        """
        Build the top status line.
        """
        if self.demo_mode == "Solo":
            return (
                f"Mode: Solo | Profile: {self.rules_profile} | "
                f"Round {stats['round']}/{active_environment.TOTAL_ROUNDS} | "
                f"Stones {active_environment.stones_remaining} | "
                f"Score {stats['score']} | Failures {stats['failures']}"
            )

        if self.demo_mode == "Human vs AI":
            first_player = "Human"
            second_player = "AI"
        else:
            first_player = "AI 1"
            second_player = "AI 2"

        first_score = self.player_environments[first_player].get_current_score()
        second_score = self.player_environments[second_player].get_current_score()
        first_progress = self.get_player_progress_text(first_player)
        second_progress = self.get_player_progress_text(second_player)

        return (
            f"Mode: {self.demo_mode} | Profile: {self.rules_profile} | "
            f"Turn: {self.build_turn_label()} | "
            f"{first_player}: {first_score} ({first_progress}) | "
            f"{second_player}: {second_score} ({second_progress})"
        )

    def get_player_progress_text(self, player_name):
        """
        Summarize each player's separate board progress for versus modes.
        """
        player_environment = self.player_environments[player_name]

        if player_environment.is_game_over == True:
            return "done"

        return (
            f"R{player_environment.current_round_number}/"
            f"{player_environment.TOTAL_ROUNDS}, "
            f"{player_environment.stones_remaining} stones"
        )

    def build_turn_label(self):
        """
        Show when the AI is about to play automatically.
        """
        if self.ai_response_pending == True and self.active_player == "AI":
            return "AI playing"

        return self.active_player

    def update_button_states(self):
        """
        Disable manual buttons while AI is taking a turn.
        """
        allow_human_buttons = True

        if self.is_match_finished() == True:
            allow_human_buttons = False
        elif self.demo_mode == "AI vs AI":
            allow_human_buttons = False
        elif self.demo_mode == "Human vs AI" and self.active_player == "AI":
            allow_human_buttons = False
        elif self.ai_response_pending == True:
            allow_human_buttons = False

        self.safe_button.setEnabled(allow_human_buttons)
        self.risky_button.setEnabled(allow_human_buttons)
        self.multi_button.setEnabled(allow_human_buttons)
        self.ai_step_button.setEnabled(self.is_match_finished() == False)

    def show_match_result_popup_if_needed(self):
        """
        Show the winner once when a versus match finishes.
        """
        if self.demo_mode == "Solo":
            return

        if self.match_result_shown == True:
            return

        if self.is_match_finished() == False:
            return

        self.match_result_shown = True
        result_text = self.get_match_result_text()
        QTimer.singleShot(
            0,
            lambda: QMessageBox.information(self, "Match Finished", result_text)
        )

    def show_rules_summary(self):
        """
        Show rules, rewards, and simplifications.
        """
        environment = DiketoEnvironment(rules_profile=self.rules_profile)
        message = (
            f"Current profile: {self.rules_profile}\n\n"
            "Action reward rules:\n"
        )

        for action_index in range(len(environment.ACTION_NAMES)):
            # Format action name for display
            action_name = environment.ACTION_NAMES[action_index]
            if action_name == "safe_pick":
                display_name = "Safe Pick"
            elif action_name == "risky_pick":
                display_name = "Risky Pick"
            else:
                display_name = "Multi Pick"
                
            message = message + (
                f"- {display_name}: "
                f"{int(environment.ACTION_SUCCESS_PROBABILITY[action_index] * 100)}% success, "
                f"+{environment.ACTION_SUCCESS_REWARD[action_index]} reward, "
                f"{environment.ACTION_FAILURE_PENALTY[action_index]} if failed\n"
            )

        message = message + (
            "\nSimplification:\n"
            "Physical throwing, catching, and timing are represented as probabilities."
        )

        QMessageBox.information(self, "Rules / Model", message)


if __name__ == "__main__":
    application = QApplication(sys.argv)
    window = DiketoPyQtDemo()
    window.show()
    sys.exit(application.exec_())
