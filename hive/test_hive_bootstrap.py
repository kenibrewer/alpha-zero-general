"""Tests for hive.HiveBootstrap — does NOT require HuggingFace dataset."""

import numpy as np
import pytest

import nokamute
from hive.HiveBootstrap import (
    parse_uhp_result,
    filter_base_mlp_games,
    replay_game_to_examples,
)
from hive.HiveLogic import NUM_CHANNELS, BOARD_SIZE, ACTION_SIZE


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _build_short_game(num_moves=8):
    """Play a short game via nokamute and return a UHP string with WhiteWins."""
    gs = nokamute.GameState()
    for _ in range(num_moves):
        legal = gs.legal_moves()
        if not legal:
            break
        gs.apply_move(legal[0])
    game_str = gs.game_string()
    # Replace in-progress result with WhiteWins for testing
    parts = game_str.split(';')
    parts[1] = 'WhiteWins'
    return ';'.join(parts)


# ---------------------------------------------------------------------------
# parse_uhp_result
# ---------------------------------------------------------------------------

class TestParseUhpResult:
    def test_white_wins(self):
        assert parse_uhp_result('WhiteWins') == 1

    def test_black_wins(self):
        assert parse_uhp_result('BlackWins') == -1

    def test_draw(self):
        assert parse_uhp_result('Draw') == 0

    def test_in_progress(self):
        assert parse_uhp_result('InProgress') is None

    def test_unknown(self):
        assert parse_uhp_result('SomethingElse') is None


# ---------------------------------------------------------------------------
# filter_base_mlp_games
# ---------------------------------------------------------------------------

class TestFilterBaseMlpGames:
    def test_accepts_completed_base_mlp(self):
        uhp = _build_short_game()
        records = [{'uhp_string': uhp}]
        result = filter_base_mlp_games(records)
        assert len(result) == 1

    def test_rejects_non_base_mlp(self):
        records = [{'uhp_string': 'Base;WhiteWins;White[1];wQ'}]
        result = filter_base_mlp_games(records)
        assert len(result) == 0

    def test_rejects_in_progress(self):
        gs = nokamute.GameState()
        gs.apply_move(gs.legal_moves()[0])
        uhp = gs.game_string()  # InProgress
        records = [{'uhp_string': uhp}]
        result = filter_base_mlp_games(records)
        assert len(result) == 0

    def test_rejects_too_few_parts(self):
        records = [{'uhp_string': 'Base+MLP;WhiteWins'}]
        result = filter_base_mlp_games(records)
        assert len(result) == 0

    def test_mixed_records(self):
        uhp_good = _build_short_game()
        records = [
            {'uhp_string': uhp_good},
            {'uhp_string': 'Base;WhiteWins;White[1];wQ'},
            {'uhp_string': 'Base+MLP;InProgress;White[1];wG1'},
        ]
        result = filter_base_mlp_games(records)
        assert len(result) == 1


# ---------------------------------------------------------------------------
# replay_game_to_examples
# ---------------------------------------------------------------------------

class TestReplayGameToExamples:
    def test_produces_examples(self):
        uhp = _build_short_game(num_moves=6)
        examples = replay_game_to_examples(uhp)
        assert len(examples) > 0

    def test_example_count_matches_moves(self):
        num_moves = 6
        uhp = _build_short_game(num_moves=num_moves)
        examples = replay_game_to_examples(uhp)
        # Should produce one example per move
        assert len(examples) == num_moves

    def test_board_shape(self):
        uhp = _build_short_game(num_moves=4)
        examples = replay_game_to_examples(uhp)
        board, pi, v = examples[0]
        assert board.shape == (NUM_CHANNELS, BOARD_SIZE, BOARD_SIZE)
        assert board.dtype == np.float32

    def test_policy_shape_and_one_hot(self):
        uhp = _build_short_game(num_moves=4)
        examples = replay_game_to_examples(uhp)
        for board, pi, v in examples:
            assert pi.shape == (ACTION_SIZE,)
            assert pi.dtype == np.float32
            # Exactly one entry is 1.0, rest are 0.0
            assert np.sum(pi) == pytest.approx(1.0)
            assert np.max(pi) == 1.0
            assert np.count_nonzero(pi) == 1

    def test_value_is_plus_or_minus_one(self):
        uhp = _build_short_game(num_moves=4)
        examples = replay_game_to_examples(uhp)
        for board, pi, v in examples:
            assert v in (1.0, -1.0)

    def test_value_alternates_perspective(self):
        """White wins => move 1 (White) gets v=+1, move 2 (Black) gets v=-1, etc."""
        uhp = _build_short_game(num_moves=4)
        examples = replay_game_to_examples(uhp)
        # WhiteWins => outcome=1. White moves are odd-indexed (1,3,...), Black even (2,4,...)
        # Move 0: White's turn, v = outcome * 1 = +1
        # Move 1: Black's turn, v = outcome * -1 = -1
        for i, (board, pi, v) in enumerate(examples):
            expected = 1.0 if i % 2 == 0 else -1.0
            assert v == expected, f"Move {i}: expected v={expected}, got v={v}"

    def test_skips_draws(self):
        uhp = _build_short_game()
        parts = uhp.split(';')
        parts[1] = 'Draw'
        draw_uhp = ';'.join(parts)
        assert replay_game_to_examples(draw_uhp) == []

    def test_skips_in_progress(self):
        uhp = _build_short_game()
        parts = uhp.split(';')
        parts[1] = 'InProgress'
        ip_uhp = ';'.join(parts)
        assert replay_game_to_examples(ip_uhp) == []

    def test_empty_moves(self):
        uhp = 'Base+MLP;WhiteWins;White[1]'
        assert replay_game_to_examples(uhp) == []
