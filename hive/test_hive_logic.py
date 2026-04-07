import unittest
import numpy as np
from hive.HiveLogic import (
    BOARD_SIZE, CENTER, NUM_CHANNELS, ACTION_SIZE, PIECE_TYPE_INDEX,
    encode_board, swap_player_channels, canonical_move_ordering,
    get_valid_moves_vector,
)
from hive.mock_nokamute import GameState, Move


class TestConstants(unittest.TestCase):
    def test_board_size(self):
        self.assertEqual(BOARD_SIZE, 55)
        self.assertEqual(CENTER, 27)

    def test_num_channels(self):
        self.assertEqual(NUM_CHANNELS, 89)

    def test_action_size(self):
        self.assertEqual(ACTION_SIZE, 6144)


class TestEncodeBoard(unittest.TestCase):
    def test_empty_board(self):
        gs = GameState()
        board = encode_board(gs)
        self.assertEqual(board.shape, (NUM_CHANNELS, BOARD_SIZE, BOARD_SIZE))
        self.assertEqual(board[:85].sum(), 0.0)
        self.assertTrue(np.all(board[85] == 1.0))  # current player = 1
        self.assertTrue(np.all(board[86] == 0.0))  # turn 0
        self.assertTrue(np.all(board[87] == 0.0))  # no queens placed
        self.assertTrue(np.all(board[88] == 0.0))

    def test_single_piece_at_origin(self):
        gs = GameState()
        moves = gs.legal_moves()
        queen_move = None
        for m in moves:
            if m.piece_type == 'queen' and m.dest_q == 0 and m.dest_r == 0:
                queen_move = m
                break
        self.assertIsNotNone(queen_move)
        gs.apply_move(queen_move)
        board = encode_board(gs)
        queen_channel = PIECE_TYPE_INDEX['queen']
        self.assertEqual(board[queen_channel, CENTER, CENTER], 1.0)
        self.assertEqual(board[16, CENTER, CENTER], 1.0 / 5.0)
        p2_queen_channel = 8 + PIECE_TYPE_INDEX['queen']
        self.assertEqual(board[p2_queen_channel, CENTER, CENTER], 0.0)

    def test_centering_on_queen(self):
        gs = GameState()
        queen_move = Move('place', 'queen', dest_q=0, dest_r=0)
        gs.apply_move(queen_move)
        opp_move = Move('place', 'queen', dest_q=1, dest_r=0)
        gs.apply_move(opp_move)
        board = encode_board(gs)
        self.assertEqual(board[PIECE_TYPE_INDEX['queen'], CENTER, CENTER], 1.0)
        p2_queen_ch = 8 + PIECE_TYPE_INDEX['queen']
        self.assertEqual(board[p2_queen_ch, CENTER + 1, CENTER], 1.0)

    def test_stacked_pieces(self):
        gs = GameState.from_test_state(
            pieces=[
                ('queen', 1, 0, 0, 1),
                ('ant', -1, 1, 0, 1),
                ('beetle', 1, 1, 0, 2),
            ],
            current_player=-1,
            queen_placed={1: True, -1: False},
        )
        board = encode_board(gs)
        p2_ant_ch = 8 + PIECE_TYPE_INDEX['ant']
        self.assertEqual(board[p2_ant_ch, CENTER + 1, CENTER], 1.0)
        layer1_p1_beetle_ch = 17 + PIECE_TYPE_INDEX['beetle']
        self.assertEqual(board[layer1_p1_beetle_ch, CENTER + 1, CENTER], 1.0)
        layer1_height_ch = 17 + 16
        self.assertEqual(board[layer1_height_ch, CENTER + 1, CENTER], 2.0 / 5.0)


class TestSwapPlayerChannels(unittest.TestCase):
    def test_swap_roundtrip(self):
        gs = GameState()
        gs.apply_move(Move('place', 'queen', dest_q=0, dest_r=0))
        gs.apply_move(Move('place', 'queen', dest_q=1, dest_r=0))
        board = encode_board(gs)
        swapped = swap_player_channels(board)
        double_swapped = swap_player_channels(swapped)
        np.testing.assert_array_equal(board, double_swapped)

    def test_swap_exchanges_players(self):
        gs = GameState()
        gs.apply_move(Move('place', 'queen', dest_q=0, dest_r=0))
        board = encode_board(gs)
        swapped = swap_player_channels(board)
        np.testing.assert_array_equal(
            board[PIECE_TYPE_INDEX['queen']],
            swapped[8 + PIECE_TYPE_INDEX['queen']],
        )


class TestCanonicalMoveOrdering(unittest.TestCase):
    def test_ordering_is_deterministic(self):
        moves = [
            Move('place', 'ant', dest_q=2, dest_r=0),
            Move('place', 'queen', dest_q=0, dest_r=1),
            Move('place', 'ant', dest_q=1, dest_r=0),
        ]
        sorted1 = canonical_move_ordering(moves)
        sorted2 = canonical_move_ordering(moves[::-1])
        for a, b in zip(sorted1, sorted2):
            self.assertEqual(a.sort_key(), b.sort_key())

    def test_placements_before_movements(self):
        moves = [
            Move('move', 'ant', dest_q=1, dest_r=0, source_q=0, source_r=0),
            Move('place', 'queen', dest_q=2, dest_r=0),
        ]
        sorted_moves = canonical_move_ordering(moves)
        self.assertEqual(sorted_moves[0].move_type, 'place')
        self.assertEqual(sorted_moves[1].move_type, 'move')


class TestGetValidMovesVector(unittest.TestCase):
    def test_initial_valid_moves(self):
        gs = GameState()
        valids = get_valid_moves_vector(gs)
        self.assertEqual(valids.shape, (ACTION_SIZE,))
        self.assertTrue(valids.sum() > 0)
        self.assertTrue(valids.sum() <= ACTION_SIZE)

    def test_valid_moves_match_legal_moves_count(self):
        gs = GameState()
        valids = get_valid_moves_vector(gs)
        legal = gs.legal_moves()
        self.assertEqual(int(valids.sum()), len(legal))


if __name__ == '__main__':
    unittest.main()
