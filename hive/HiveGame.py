"""
HiveGame.py -- Implements the Game interface for the Hive board game.

Uses nokamute for game logic and HiveLogic for board encoding.
"""

from Game import Game
import nokamute
from hive.HiveLogic import (
    BOARD_SIZE, NUM_CHANNELS, ACTION_SIZE,
    encode_board, swap_player_channels, canonical_move_ordering,
    get_valid_moves_vector, decode_action,
)
import numpy as np


class HiveGame(Game):
    def __init__(self):
        super().__init__()
        self._states = {}  # bytes -> (GameState, real_current_player)

    def _register(self, board, game_state, real_player):
        self._states[board.tobytes()] = (game_state, real_player)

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
        gs, real_player = self._lookup(board)
        gs_new = gs.clone()
        move = decode_action(action, gs_new)
        gs_new.apply_move(move)
        next_real_player = -real_player
        new_board = encode_board(gs_new)
        self._register(new_board, gs_new, next_real_player)
        return (new_board, -player)

    def getValidMoves(self, board, player):
        gs, _ = self._lookup(board)
        return get_valid_moves_vector(gs)

    def getGameEnded(self, board, player):
        gs, real_player = self._lookup(board)
        if not gs.is_over():
            return 0
        winner = gs.winner()
        if winner == 0:
            return 1e-4  # draw
        # winner is 1 (White) or -1 (Black)
        # real_player tracks which "player" value corresponds to White
        # If real_player==1, White is player 1. winner*real_player gives result from player's perspective
        return winner * real_player

    def getCanonicalForm(self, board, player):
        if player == 1:
            return board
        canonical = swap_player_channels(board)
        gs, real_player = self._lookup(board)
        # Flip real_player: the canonical board presents the game from
        # the opposite perspective, so winner interpretation must flip too.
        self._register(canonical, gs, -real_player)
        return canonical

    def getSymmetries(self, board, pi):
        return [(board, pi)]  # D6 symmetry handled by equivariant architecture

    def stringRepresentation(self, board):
        return board.tobytes()

    @staticmethod
    def display(board):
        piece_channels = board[:16]
        occupied = np.any(piece_channels > 0, axis=0)
        positions = np.argwhere(occupied)
        if len(positions) == 0:
            print("Empty board")
            return
        print(f"Board has {len(positions)} occupied positions (layer 0)")
        for pos in positions:
            q, r = pos[0] - 27, pos[1] - 27
            print(f"  ({q:+d}, {r:+d})", end="")
        print()
