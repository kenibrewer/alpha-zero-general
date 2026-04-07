import unittest
import numpy as np
import sys, os
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from hive.HiveGame import HiveGame
from hive.HiveLogic import NUM_CHANNELS, BOARD_SIZE, ACTION_SIZE

class TestHiveGameInterface(unittest.TestCase):
    def setUp(self):
        self.game = HiveGame()

    def test_get_init_board(self):
        board = self.game.getInitBoard()
        self.assertEqual(board.shape, (NUM_CHANNELS, BOARD_SIZE, BOARD_SIZE))

    def test_get_board_size(self):
        self.assertEqual(self.game.getBoardSize(), (NUM_CHANNELS, BOARD_SIZE))

    def test_get_action_size(self):
        self.assertEqual(self.game.getActionSize(), ACTION_SIZE)

    def test_get_valid_moves(self):
        board = self.game.getInitBoard()
        valids = self.game.getValidMoves(board, 1)
        self.assertEqual(valids.shape, (ACTION_SIZE,))
        self.assertTrue(valids.sum() > 0)

    def test_get_next_state(self):
        board = self.game.getInitBoard()
        valids = self.game.getValidMoves(board, 1)
        action = np.where(valids == 1)[0][0]
        next_board, next_player = self.game.getNextState(board, 1, action)
        self.assertEqual(next_board.shape, board.shape)
        self.assertEqual(next_player, -1)

    def test_get_game_ended_not_over(self):
        board = self.game.getInitBoard()
        result = self.game.getGameEnded(board, 1)
        self.assertEqual(result, 0)

    def test_canonical_form_player1_identity(self):
        board = self.game.getInitBoard()
        canonical = self.game.getCanonicalForm(board, 1)
        np.testing.assert_array_equal(board, canonical)

    def test_canonical_form_player_neg1_swaps(self):
        board = self.game.getInitBoard()
        valids = self.game.getValidMoves(board, 1)
        action = np.where(valids == 1)[0][0]
        next_board, next_player = self.game.getNextState(board, 1, action)
        self.assertEqual(next_player, -1)
        canonical = self.game.getCanonicalForm(next_board, -1)
        self.assertFalse(np.array_equal(next_board, canonical))

    def test_get_symmetries_returns_identity(self):
        board = self.game.getInitBoard()
        pi = np.ones(ACTION_SIZE) / ACTION_SIZE
        syms = self.game.getSymmetries(board, pi)
        self.assertEqual(len(syms), 1)
        np.testing.assert_array_equal(syms[0][0], board)
        np.testing.assert_array_equal(syms[0][1], pi)

    def test_string_representation(self):
        board = self.game.getInitBoard()
        s = self.game.stringRepresentation(board)
        self.assertIsInstance(s, (str, bytes))

    def test_mcts_flow(self):
        board = self.game.getInitBoard()
        canonical = self.game.getCanonicalForm(board, 1)
        valids = self.game.getValidMoves(canonical, 1)
        action = np.where(valids == 1)[0][0]
        next_board, next_player = self.game.getNextState(canonical, 1, action)
        next_canonical = self.game.getCanonicalForm(next_board, next_player)
        next_valids = self.game.getValidMoves(next_canonical, 1)
        self.assertTrue(next_valids.sum() > 0)

    def test_coach_flow(self):
        board = self.game.getInitBoard()
        cur_player = 1
        canonical = self.game.getCanonicalForm(board, cur_player)
        valids = self.game.getValidMoves(canonical, 1)
        action = np.where(valids == 1)[0][0]
        next_board, next_player = self.game.getNextState(board, cur_player, action)
        self.assertEqual(next_player, -1)
        canonical2 = self.game.getCanonicalForm(next_board, next_player)
        valids2 = self.game.getValidMoves(canonical2, 1)
        self.assertTrue(valids2.sum() > 0)

    def test_multiple_episodes_clears_cache(self):
        board1 = self.game.getInitBoard()
        valids = self.game.getValidMoves(board1, 1)
        action = np.where(valids == 1)[0][0]
        self.game.getNextState(board1, 1, action)
        cache_size_1 = len(self.game._states)
        self.assertTrue(cache_size_1 > 0)
        board2 = self.game.getInitBoard()
        cache_size_2 = len(self.game._states)
        self.assertEqual(cache_size_2, 1)

if __name__ == '__main__':
    unittest.main()
