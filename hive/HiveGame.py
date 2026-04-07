"""
HiveGame.py -- Implements the Game interface for the Hive board game.

Uses nokamute for game logic and HiveLogic for board encoding.
"""

from Game import Game
import nokamute
from hive.HiveLogic import (
    BOARD_SIZE, CENTER, NUM_CHANNELS, NUM_PIECE_TYPES, CHANNELS_PER_LAYER,
    MAX_STACK_HEIGHT, ACTION_SIZE,
    encode_board, swap_player_channels, canonical_move_ordering,
    get_valid_moves_vector, decode_action,
)
import numpy as np


class HiveGame(Game):
    def __init__(self):
        super().__init__()
        self._states = {}  # bytes -> (GameState, real_current_player, sorted_moves)

    def _register(self, board, game_state, real_player, sorted_moves=None):
        self._states[board.tobytes()] = (game_state, real_player, sorted_moves)

    def _lookup(self, board):
        key = board.tobytes()
        if key not in self._states:
            raise KeyError("Board not found in state registry.")
        return self._states[key]

    def getInitBoard(self):
        self._states = {}
        gs = nokamute.GameState()
        board = encode_board(gs)
        self._register(board, gs, 1)
        return board

    def getBoardSize(self):
        return (NUM_CHANNELS, BOARD_SIZE)

    def getActionSize(self):
        return ACTION_SIZE

    def getNextState(self, board, player, action):
        gs, real_player, cached_moves = self._lookup(board)
        gs_new = gs.clone()
        move = decode_action(action, gs_new, sorted_moves=cached_moves)
        gs_new.apply_move(move)
        next_real_player = -real_player
        new_board = encode_board(gs_new)
        self._register(new_board, gs_new, next_real_player)
        return (new_board, -player)

    def getValidMoves(self, board, player):
        gs, real_player, cached_moves = self._lookup(board)
        if cached_moves is None:
            cached_moves = canonical_move_ordering(gs.legal_moves())
            self._register(board, gs, real_player, cached_moves)
        valids = np.zeros(ACTION_SIZE, dtype=np.float32)
        n = min(len(cached_moves), ACTION_SIZE)
        valids[:n] = 1.0
        return valids

    def getGameEnded(self, board, player):
        gs, real_player, _ = self._lookup(board)
        if not gs.is_over():
            return 0
        winner = gs.winner()
        if winner == 0:
            return 1e-4  # draw
        return winner * real_player

    def getCanonicalForm(self, board, player):
        if player == 1:
            return board
        key = board.tobytes()
        canonical = swap_player_channels(board)
        canonical_key = canonical.tobytes()
        if canonical_key not in self._states:
            gs, real_player, _ = self._states[key]
            self._register(canonical, gs, -real_player)
        return canonical

    def getSymmetries(self, board, pi):
        return [(board, pi)]  # D6 symmetry handled by equivariant architecture

    def stringRepresentation(self, board):
        return board.tobytes()

    @staticmethod
    def display(board):
        # Check all piece channels across all stack layers
        num_piece_ch = CHANNELS_PER_LAYER * MAX_STACK_HEIGHT
        piece_channels = board[:num_piece_ch]
        occupied = np.any(piece_channels > 0, axis=0)
        positions = np.argwhere(occupied)
        if len(positions) == 0:
            print("Empty board")
            return
        print(f"Board has {len(positions)} occupied positions")
        for pos in positions:
            q, r = pos[0] - CENTER, pos[1] - CENTER
            print(f"  ({q:+d}, {r:+d})", end="")
        print()
