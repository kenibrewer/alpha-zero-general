"""
Tests for HiveLogic.py — uses real nokamute PyO3 bindings.
"""
import unittest
import numpy as np
import nokamute

from hive.HiveLogic import (
    BOARD_SIZE, CENTER, NUM_CHANNELS, ACTION_SIZE,
    PIECE_TYPE_INDEX, PIECE_TYPES, NUM_PIECE_TYPES,
    CHANNELS_PER_LAYER, MAX_STACK_HEIGHT, MAX_TURNS,
    encode_board, swap_player_channels, canonical_move_ordering,
    get_valid_moves_vector, decode_action,
)


# ---------------------------------------------------------------------------
# Helper: build a game state with both queens placed
# ---------------------------------------------------------------------------

def _build_queens_placed():
    """
    Play moves until both queens are placed, returning the GameState.

    Sequence:
      1. wB1 at (0,0)          — White beetle
      2. bG1 adjacent          — Black grasshopper
      3. wQ                    — White queen
      4. bQ                    — Black queen
    """
    gs = nokamute.GameState()
    # Move 1: White beetle
    moves = gs.legal_moves()
    gs.apply_move([m for m in moves if m.piece_type == 'beetle'][0])
    # Move 2: Black grasshopper adjacent
    moves = gs.legal_moves()
    gs.apply_move([m for m in moves
                   if m.piece_type == 'grasshopper'
                   and m.dest_q == 1 and m.dest_r == 0][0])
    # Move 3: White queen
    moves = gs.legal_moves()
    gs.apply_move([m for m in moves if m.piece_type == 'queen'][0])
    # Move 4: Black queen
    moves = gs.legal_moves()
    gs.apply_move([m for m in moves if m.piece_type == 'queen'][0])
    return gs


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestConstants(unittest.TestCase):
    def test_board_size(self):
        self.assertEqual(BOARD_SIZE, 55)
        self.assertEqual(CENTER, 27)

    def test_num_channels(self):
        self.assertEqual(NUM_CHANNELS, 89)
        self.assertEqual(CHANNELS_PER_LAYER * MAX_STACK_HEIGHT + 4, NUM_CHANNELS)

    def test_action_size(self):
        self.assertEqual(ACTION_SIZE, 6144)

    def test_piece_types(self):
        self.assertEqual(NUM_PIECE_TYPES, 8)
        self.assertEqual(len(PIECE_TYPES), 8)
        self.assertIn('queen', PIECE_TYPES)
        self.assertIn('pillbug', PIECE_TYPES)
        for i, pt in enumerate(PIECE_TYPES):
            self.assertEqual(PIECE_TYPE_INDEX[pt], i)


class TestEncodeBoardEmpty(unittest.TestCase):
    """Encoding of a brand-new game (no pieces on board yet)."""

    def test_shape(self):
        gs = nokamute.GameState()
        board = encode_board(gs)
        self.assertEqual(board.shape, (NUM_CHANNELS, BOARD_SIZE, BOARD_SIZE))
        self.assertEqual(board.dtype, np.float32)

    def test_piece_planes_zero(self):
        gs = nokamute.GameState()
        board = encode_board(gs)
        # All 85 piece channels should be zero
        np.testing.assert_array_equal(board[:85], 0.0)

    def test_global_planes(self):
        gs = nokamute.GameState()
        board = encode_board(gs)
        # Current player = White (1) → 1.0
        np.testing.assert_array_equal(board[85], 1.0)
        # Turn 0
        np.testing.assert_array_equal(board[86], 0.0)
        # No queens placed
        np.testing.assert_array_equal(board[87], 0.0)
        np.testing.assert_array_equal(board[88], 0.0)


class TestEncodeBoardSinglePiece(unittest.TestCase):
    """Encoding after White's first move (one piece on board)."""

    def test_single_piece_at_center(self):
        gs = nokamute.GameState()
        moves = gs.legal_moves()
        # Place a beetle at (0, 0) — all first moves go to origin
        beetle_move = [m for m in moves if m.piece_type == 'beetle'][0]
        gs.apply_move(beetle_move)

        board = encode_board(gs)

        # No queen placed, so centering uses centroid = (0,0) → CENTER
        beetle_ch = PIECE_TYPE_INDEX['beetle']
        self.assertEqual(board[beetle_ch, CENTER, CENTER], 1.0)

        # Height channel layer 0
        self.assertAlmostEqual(board[16, CENTER, CENTER], 1.0 / 5.0)

        # P2 channels at same position should be 0
        p2_beetle_ch = NUM_PIECE_TYPES + PIECE_TYPE_INDEX['beetle']
        self.assertEqual(board[p2_beetle_ch, CENTER, CENTER], 0.0)

        # Current player should be Black (-1) → 0.0
        np.testing.assert_array_equal(board[85], 0.0)

        # Turn 1
        expected_turn = 1.0 / MAX_TURNS
        np.testing.assert_array_almost_equal(board[86], expected_turn)


class TestCenteringOnQueen(unittest.TestCase):
    """Board should center on White queen when it is placed."""

    def test_queen_at_center(self):
        gs = _build_queens_placed()

        # Find White queen position
        wq_pos = None
        for p in gs.pieces():
            if p.piece_type == 'queen' and p.color == 1:
                wq_pos = (p.q, p.r)
                break
        self.assertIsNotNone(wq_pos)

        board = encode_board(gs)
        queen_ch = PIECE_TYPE_INDEX['queen']
        # White queen should be at CENTER, CENTER
        self.assertEqual(board[queen_ch, CENTER, CENTER], 1.0)

        # White queen placed plane should be 1
        np.testing.assert_array_equal(board[87], 1.0)
        # Black queen placed plane should be 1
        np.testing.assert_array_equal(board[88], 1.0)


class TestCentroidCentering(unittest.TestCase):
    """When no queen is placed, board centers on centroid of pieces."""

    def test_two_pieces_centroid(self):
        gs = nokamute.GameState()
        # Place white piece at (0, 0)
        moves = gs.legal_moves()
        gs.apply_move([m for m in moves if m.piece_type == 'ant'][0])
        # Place black piece adjacent
        moves = gs.legal_moves()
        gs.apply_move(moves[0])

        board = encode_board(gs)
        # Both pieces should be near CENTER (centroid-centered)
        # Just verify something is encoded and centered
        piece_planes = board[:16]
        occupied = np.any(piece_planes > 0, axis=0)
        positions = np.argwhere(occupied)
        self.assertEqual(len(positions), 2)
        # Centroid of positions should be near CENTER
        mean_q = positions[:, 0].mean()
        mean_r = positions[:, 1].mean()
        self.assertAlmostEqual(mean_q, CENTER, delta=1)
        self.assertAlmostEqual(mean_r, CENTER, delta=1)


class TestStackedPieceEncoding(unittest.TestCase):
    """Test that stacked pieces (beetle climbing) are encoded in correct layers."""

    def test_beetle_stack_encoding(self):
        """Play enough moves to get a beetle on top and verify layer encoding."""
        import random
        random.seed(123)
        # Play a random game looking for stacking
        gs = nokamute.GameState()
        for _ in range(60):
            moves = gs.legal_moves()
            if not moves or gs.is_over():
                break
            gs.apply_move(random.choice(moves))

        pieces = gs.pieces()
        # Group by position to find stacks
        from collections import defaultdict
        stacks = defaultdict(list)
        for p in pieces:
            stacks[(p.q, p.r)].append(p)
        multi = {pos: s for pos, s in stacks.items() if len(s) > 1}

        if not multi:
            self.skipTest("Random game didn't produce stacking — try different seed")

        board = encode_board(gs)
        # Verify a stacked position has pieces in multiple layers
        for (q, r), stack in multi.items():
            stack.sort(key=lambda p: p.stack_height)
            # Find White queen for centering
            wq = None
            for p in pieces:
                if p.piece_type == 'queen' and p.color == 1:
                    wq = (p.q, p.r)
            if wq:
                bq = q - wq[0] + CENTER
                br = r - wq[1] + CENTER
            else:
                continue
            if not (0 <= bq < BOARD_SIZE and 0 <= br < BOARD_SIZE):
                continue

            # Bottom piece should be in layer 0
            bottom = stack[0]
            bottom_ch = PIECE_TYPE_INDEX[bottom.piece_type]
            if bottom.color == -1:
                bottom_ch += NUM_PIECE_TYPES
            self.assertEqual(board[bottom_ch, bq, br], 1.0,
                             f"Bottom piece {bottom.piece_type} not in layer 0")

            # Top piece should be in layer len(stack)-1
            top = stack[-1]
            layer = len(stack) - 1
            top_ch = layer * CHANNELS_PER_LAYER + PIECE_TYPE_INDEX[top.piece_type]
            if top.color == -1:
                top_ch += NUM_PIECE_TYPES
            self.assertEqual(board[top_ch, bq, br], 1.0,
                             f"Top piece {top.piece_type} not in layer {layer}")
            break  # One stack verified is enough


class TestSwapPlayerChannels(unittest.TestCase):

    def test_roundtrip(self):
        """Swapping twice returns the original board."""
        gs = _build_queens_placed()
        board = encode_board(gs)
        double_swapped = swap_player_channels(swap_player_channels(board))
        np.testing.assert_array_equal(board, double_swapped)

    def test_channel_exchange(self):
        """P1 piece channels become P2 and vice versa."""
        gs = nokamute.GameState()
        moves = gs.legal_moves()
        gs.apply_move([m for m in moves if m.piece_type == 'beetle'][0])

        board = encode_board(gs)
        swapped = swap_player_channels(board)

        beetle_ch = PIECE_TYPE_INDEX['beetle']
        p2_beetle_ch = NUM_PIECE_TYPES + beetle_ch

        # Original: P1 beetle at center; swapped: that should be in P2 slot
        np.testing.assert_array_equal(
            board[beetle_ch], swapped[p2_beetle_ch]
        )
        np.testing.assert_array_equal(
            board[p2_beetle_ch], swapped[beetle_ch]
        )

    def test_current_player_flipped(self):
        gs = nokamute.GameState()
        board = encode_board(gs)
        swapped = swap_player_channels(board)
        # Original current_player = 1.0, swapped = 0.0
        np.testing.assert_array_equal(board[85], 1.0)
        np.testing.assert_array_equal(swapped[85], 0.0)

    def test_queen_placed_swapped(self):
        gs = _build_queens_placed()
        board = encode_board(gs)
        swapped = swap_player_channels(board)
        np.testing.assert_array_equal(board[87], swapped[88])
        np.testing.assert_array_equal(board[88], swapped[87])


class TestCanonicalMoveOrdering(unittest.TestCase):

    def test_determinism(self):
        """Same moves in different order produce same canonical ordering."""
        gs = nokamute.GameState()
        moves = gs.legal_moves()
        sorted1 = canonical_move_ordering(moves)
        sorted2 = canonical_move_ordering(list(reversed(moves)))
        self.assertEqual(len(sorted1), len(sorted2))
        for a, b in zip(sorted1, sorted2):
            self.assertEqual(a.sort_key(), b.sort_key())

    def test_place_before_move(self):
        """Placement moves sort before movement moves."""
        gs = _build_queens_placed()
        moves = gs.legal_moves()
        sorted_moves = canonical_move_ordering(moves)

        saw_move = False
        for m in sorted_moves:
            if m.move_type == 'move':
                saw_move = True
            elif m.move_type == 'place' and saw_move:
                self.fail("Found 'place' after 'move' — ordering is wrong")


class TestGetValidMovesVector(unittest.TestCase):

    def test_shape(self):
        gs = nokamute.GameState()
        valids = get_valid_moves_vector(gs)
        self.assertEqual(valids.shape, (ACTION_SIZE,))
        self.assertEqual(valids.dtype, np.float32)

    def test_matches_legal_move_count(self):
        gs = nokamute.GameState()
        valids = get_valid_moves_vector(gs)
        legal = gs.legal_moves()
        self.assertEqual(int(valids.sum()), len(legal))

    def test_after_several_moves(self):
        gs = _build_queens_placed()
        valids = get_valid_moves_vector(gs)
        legal = gs.legal_moves()
        self.assertEqual(int(valids.sum()), len(legal))
        self.assertTrue(valids.sum() > 0)

    def test_valid_indices_contiguous(self):
        """Valid moves should be at indices 0..n-1 (indexed legal moves)."""
        gs = nokamute.GameState()
        valids = get_valid_moves_vector(gs)
        n = int(valids.sum())
        # First n entries should be 1, rest 0
        np.testing.assert_array_equal(valids[:n], 1.0)
        np.testing.assert_array_equal(valids[n:], 0.0)


class TestDecodeAction(unittest.TestCase):

    def test_roundtrip(self):
        """decode_action(i) returns the i-th canonical move."""
        gs = nokamute.GameState()
        moves = canonical_move_ordering(gs.legal_moves())
        for i, expected_move in enumerate(moves):
            decoded = decode_action(i, gs)
            self.assertEqual(decoded.sort_key(), expected_move.sort_key())

    def test_roundtrip_after_moves(self):
        gs = _build_queens_placed()
        moves = canonical_move_ordering(gs.legal_moves())
        for i, expected_move in enumerate(moves):
            decoded = decode_action(i, gs)
            self.assertEqual(decoded.sort_key(), expected_move.sort_key())

    def test_out_of_range(self):
        gs = nokamute.GameState()
        with self.assertRaises(ValueError):
            decode_action(-1, gs)
        with self.assertRaises(ValueError):
            decode_action(ACTION_SIZE, gs)
        with self.assertRaises(ValueError):
            decode_action(ACTION_SIZE - 1, gs)  # beyond legal moves count


if __name__ == '__main__':
    unittest.main()
