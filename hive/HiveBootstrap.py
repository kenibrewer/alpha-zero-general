"""
Bootstrap data pipeline for Hive.

Downloads human game data from HuggingFace, filters to Base+MLP games,
replays through nokamute, and produces training examples.

Usage:
    python -m hive.HiveBootstrap --output bootstrap_examples.pkl --max-games 10000
"""
import os
import sys
import argparse
from pickle import Pickler
from tqdm import tqdm
import numpy as np

sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

import nokamute
from hive.HiveLogic import (
    NUM_CHANNELS, BOARD_SIZE, ACTION_SIZE,
    encode_board, canonical_move_ordering,
)


def parse_uhp_result(result_str):
    """Parse UHP result string into numeric outcome."""
    if result_str == 'WhiteWins':
        return 1
    elif result_str == 'BlackWins':
        return -1
    elif result_str == 'Draw':
        return 0
    return None


def filter_base_mlp_games(records):
    """Filter dataset records to completed Base+MLP games."""
    filtered = []
    for r in records:
        uhp = r['uhp_string']
        if not uhp.startswith('Base+MLP;'):
            continue
        parts = uhp.split(';')
        if len(parts) < 4:
            continue
        result = parts[1]
        if parse_uhp_result(result) is None:
            continue
        filtered.append(r)
    return filtered


def replay_game_to_examples(uhp_string):
    """
    Replay a UHP game string and produce training examples.

    Returns list of (board, pi, v) where:
    - board: (NUM_CHANNELS, BOARD_SIZE, BOARD_SIZE) numpy tensor
    - pi: one-hot policy vector of the move actually played
    - v: +1 if current player eventually won, -1 if lost
    """
    parts = uhp_string.split(';')
    result_str = parts[1]
    outcome = parse_uhp_result(result_str)
    if outcome is None or outcome == 0:
        return []  # skip draws and in-progress

    move_strings = [m.strip() for m in parts[3:] if m.strip()]
    if not move_strings:
        return []

    gs = nokamute.GameState()
    examples = []

    for move_str in move_strings:
        current_player = gs.current_player()  # 1=White, -1=Black
        board = encode_board(gs)

        # Get legal moves in canonical order
        legal = gs.legal_moves()
        sorted_moves = canonical_move_ordering(legal)

        # Parse the UHP move string
        try:
            played_move = gs.parse_move(move_str)
        except Exception:
            break  # unparseable move, stop

        # Find which canonical index this move corresponds to
        played_key = played_move.sort_key()
        action_index = None
        for i, m in enumerate(sorted_moves):
            if m.sort_key() == played_key:
                action_index = i
                break

        if action_index is None:
            break  # move not found in legal moves

        # One-hot policy
        pi = np.zeros(ACTION_SIZE, dtype=np.float32)
        pi[action_index] = 1.0

        # Value: outcome from current player's perspective
        v = float(outcome * current_player)

        examples.append((board, pi, v))
        gs.apply_move(played_move)

    return examples


def load_dataset(max_games=None):
    """Load the HuggingFace dataset of Hive games. Requires: pip install datasets"""
    from datasets import load_dataset as hf_load
    ds = hf_load('rhstephens/hive-player-games', split='train')
    records = [{'uhp_string': row['uhp_string']} for row in ds]
    filtered = filter_base_mlp_games(records)
    if max_games:
        filtered = filtered[:max_games]
    return filtered


def generate_bootstrap_examples(records, max_examples=None):
    """Generate training examples from a list of game records."""
    all_examples = []
    for r in tqdm(records, desc='Replaying games'):
        examples = replay_game_to_examples(r['uhp_string'])
        all_examples.extend(examples)
        if max_examples and len(all_examples) >= max_examples:
            all_examples = all_examples[:max_examples]
            break
    return all_examples


def main():
    parser = argparse.ArgumentParser(description='Generate bootstrap training data for Hive')
    parser.add_argument('--output', type=str, default='bootstrap_examples.pkl')
    parser.add_argument('--max-games', type=int, default=None)
    parser.add_argument('--max-examples', type=int, default=None)
    args = parser.parse_args()

    print('Loading dataset from HuggingFace...')
    records = load_dataset(max_games=args.max_games)
    print(f'Filtered to {len(records)} Base+MLP games')

    print('Generating training examples...')
    examples = generate_bootstrap_examples(records, max_examples=args.max_examples)
    print(f'Generated {len(examples)} training examples')

    print(f'Saving to {args.output}...')
    with open(args.output, 'wb') as f:
        Pickler(f).dump(examples)
    print('Done.')


if __name__ == '__main__':
    main()
