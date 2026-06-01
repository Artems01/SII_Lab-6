import os
import sys
import numpy as np

sys.path.append(
    os.path.dirname(
        os.path.dirname(
            os.path.abspath(__file__)
        )
    )
)
from game import Game
from functions_game import get_stone_groups, has_no_liberties


class AtariGoEnv:
    def __init__(self, size=5):  # 5x5 для обучения
        self.size = size
        self.game = Game(board_size=(size, size))
        self.max_moves = size * size
        self.reset()

    def reset(self):
        self.game.board = np.zeros((self.size, self.size), dtype=int)
        self.game.black_turn = True
        self.game.prisoners = {'black': 0, 'white': 0}
        self.moves_count = 0
        return self.get_state()

    def get_state(self):
        return tuple(self.game.board.flatten())

    def get_valid_actions(self):
        actions = []
        for col in range(self.size):
            for row in range(self.size):
                if self.game.is_valid_move(col, row):
                    action = col * self.size + row
                    actions.append(action)
        return actions

    def count_liberties(self, board, group):
        """Считает количество свобод у группы камней."""
        liberties = set()
        for x, y in group:
            neighbors = [
                (x - 1, y), (x + 1, y),
                (x, y - 1), (x, y + 1)
            ]
            for nx, ny in neighbors:
                if 0 <= nx < board.shape[0] and 0 <= ny < board.shape[1]:
                    if board[nx, ny] == 0:
                        liberties.add((nx, ny))
        return len(liberties)

    def calculate_positional_reward(self, was_black_turn):
        """
        Позиционная награда — оценивает улучшение позиции после хода.
        Это даёт агенту сигнал КАЖДЫЙ ход, а не только в конце.
        """
        reward = 0.0
        board = self.game.board

        # Определяем цвета
        my_color = 'black' if was_black_turn else 'white'
        enemy_color = 'white' if was_black_turn else 'black'

        # 1. Считаем свободы СВОИХ групп (больше = лучше)
        for group in get_stone_groups(board, my_color):
            libs = self.count_liberties(board, group)
            reward += libs * 2.0  # Каждая свобода = +2.0

        # 2. Штраф если своя группа под атари (1 свобода) — ОПАСНО!
        for group in get_stone_groups(board, my_color):
            libs = self.count_liberties(board, group)
            if libs == 1:
                reward -= 5.0  # Сильный штраф за атари

        # 3. Если своя группа уже без свобод (убита) — очень плохо
        for group in get_stone_groups(board, my_color):
            if has_no_liberties(board, group):
                reward -= 8.0

        # 4. Атакуем врага: если у врага группа под атари — ХОРОШО!
        for group in get_stone_groups(board, enemy_color):
            libs = self.count_liberties(board, group)
            if libs == 1:
                reward += 10.0  # Награда за создание атари врагу

        # 5. Если вражеская группа без свобод (мы её захватили) — ОТЛИЧНО!
        for group in get_stone_groups(board, enemy_color):
            if has_no_liberties(board, group):
                reward += 15.0

        return reward

    def step(self, action):
        col = action // self.size
        row = action % self.size

        if not self.game.is_valid_move(col, row):
            return self.get_state(), -100.0, True, {}

        current_player = 'black' if self.game.black_turn else 'white'
        before_black = self.game.prisoners['black']
        before_white = self.game.prisoners['white']

        self.game.place_stone(col, row)

        after_black = self.game.prisoners['black']
        after_white = self.game.prisoners['white']

        # ========== УСИЛЕННАЯ СИСТЕМА НАГРАД ==========
        reward = 0.0

        # 1. Захват — ОГРОМНАЯ награда
        captured = (after_black - before_black) if current_player == 'black' else (after_white - before_white)
        if captured > 0:
            reward += 100.0  # Было 100

        # 2. Позиционная награда — УСИЛЕНА
        board = self.game.board
        my_color = 'black' if current_player == 'black' else 'white'
        enemy_color = 'white' if current_player == 'black' else 'black'

        for group in get_stone_groups(board, my_color):
            libs = self.count_liberties(board, group)
            reward += libs * 2.0  # Было 0.5, стало 2.0
            if libs == 1:
                reward -= 10  # Было -3, стало -10

        for group in get_stone_groups(board, enemy_color):
            libs = self.count_liberties(board, group)
            if libs == 1:
                reward += 20  # Было +5, стало +20

        # 3. Победа/поражение — МАКСИМАЛЬНЫЙ контраст
        winner = self.game.check_winner()
        done = False
        if winner:
            done = True
            if winner.lower() == current_player:
                reward += 2000.0  # Было +500, стало +2000!
            else:
                reward -= 2000.0  # Было -500, стало -2000!

        # 4. Обычный ход — НЕЙТРАЛЬНО (убираем штраф -0.1!)
        # Агент не наказан за "просто ход"

        self.moves_count += 1
        if self.moves_count >= self.max_moves:
            done = True
            reward -= 100.0

        self.game.black_turn = not self.game.black_turn
        return self.get_state(), reward, done, {}
