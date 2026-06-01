import pygame
import numpy as np
import sys
from functions_game import xy_to_colrow, has_no_liberties, get_stone_groups
from contants import BOARD_WIDTH, BOARD_BROWN, BLACK, WHITE, STONE_RADIUS, DOT_RADIUS, WINNING_SCORE

class Game:
    def __init__(self, board_size=(5, 5)):
        self.size = board_size[0]
        self.board = np.zeros((self.size, self.size), dtype=int)
        self.prisoners = {'black': 0, 'white': 0}
        self.black_turn = True
        self.game_over = False
        self.winner = None

        # Для отрисовки
        self.screen = None
        self.font = None
        self.place_sound = None

    def init_pygame(self):
        """Инициализация pygame (вызывается из главного файла)"""
        pygame.init()
        self.screen = pygame.display.set_mode((BOARD_WIDTH, BOARD_WIDTH))
        pygame.display.set_caption("Atari-Go")
        self.font = pygame.font.SysFont("arial", 36)
        try:
            self.place_sound = pygame.mixer.Sound("move_fishki.wav")
        except:
            self.place_sound = None

    # ==================== ЛОГИКА ИГРЫ ====================

    def is_valid_move(self, col, row):
        if col < 0 or col >= self.size or row < 0 or row >= self.size:
            return False
        return self.board[col, row] == 0

    def place_stone(self, col, row):
        """Ставит камень и обрабатывает захваты"""
        player = 1 if self.black_turn else 2
        self.board[col, row] = player
        self.handle_captures()

    def handle_captures(self):
        current_color = "black" if self.black_turn else "white"
        opponent_color = "white" if self.black_turn else "black"
        captured_count = self.capture_stones(opponent_color)
        self.prisoners[current_color] += captured_count

    def capture_stones(self, color):
        color_code = 1 if color == "black" else 2
        captured_count = 0
        for group in list(get_stone_groups(self.board, color)):
            if has_no_liberties(self.board, group):
                for i, j in group:
                    self.board[i, j] = 0
                    captured_count += 1
        return captured_count

    def check_winner(self):
        if self.prisoners['black'] >= WINNING_SCORE:
            return "Black"
        elif self.prisoners['white'] >= WINNING_SCORE:
            return "White"
        return None

    def reset(self):
        """Сброс игры для RL"""
        self.board = np.zeros((self.size, self.size), dtype=int)
        self.prisoners = {'black': 0, 'white': 0}
        self.black_turn = True
        self.game_over = False
        self.winner = None

    # ==================== ОТРИСОВКА ====================

    def draw(self):
        if not self.screen:
            return

        self.screen.fill(BOARD_BROWN)

        # Рисуем линии
        inc = (BOARD_WIDTH - 90) / (self.size - 1)
        for i in range(self.size):
            start = 45 + i * inc
            pygame.draw.line(self.screen, BLACK, (45, start), (BOARD_WIDTH - 45, start))
            pygame.draw.line(self.screen, BLACK, (start, 45), (start, BOARD_WIDTH - 45))

        # Точки-хосис
        guide_dots = [3, self.size // 2, self.size - 4] if self.size > 5 else [2, self.size//2]
        for col in guide_dots:
            for row in guide_dots:
                if col < self.size and row < self.size:
                    x = 45 + col * inc
                    y = 45 + row * inc
                    pygame.draw.circle(self.screen, BLACK, (int(x), int(y)), DOT_RADIUS)

        # Рисуем камни
        for col in range(self.size):
            for row in range(self.size):
                if self.board[col, row] == 1:   # black
                    x = 45 + col * inc
                    y = 45 + row * inc
                    pygame.draw.circle(self.screen, BLACK, (int(x), int(y)), STONE_RADIUS)
                elif self.board[col, row] == 2: # white  ← ← ← ИСПРАВЛЕНО
                    x = 45 + col * inc
                    y = 45 + row * inc
                    pygame.draw.circle(self.screen, WHITE, (int(x), int(y)), STONE_RADIUS)