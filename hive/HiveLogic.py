"""
HiveLogic.py — Board encoding constants and encoder for the Hive game.

Converts nokamute GameState objects to numpy tensors and provides the
canonical action-index mapping for use with alpha-zero-general.
"""

from collections import defaultdict

import numpy as np

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

BOARD_SIZE = 55          # spatial extent of the encoded board
CENTER = 27              # board-space coordinate of the hive origin
NUM_PIECE_TYPES = 8
PIECE_TYPES = ['queen', 'beetle', 'grasshopper', 'ant', 'spider',
               'mosquito', 'ladybug', 'pillbug']
PIECE_TYPE_INDEX = {pt: i for i, pt in enumerate(PIECE_TYPES)}

MAX_STACK_HEIGHT = 5
CHANNELS_PER_LAYER = 2 * NUM_PIECE_TYPES + 1  # 17: P1 types + P2 types + height
NUM_CHANNELS = CHANNELS_PER_LAYER * MAX_STACK_HEIGHT + 4  # 89
ACTION_SIZE = 6144        # indexed legal moves (upper bound)
MAX_TURNS = 200


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _get_center_offset(pieces):
    """
    Return (q, r) centering position.

    If P1's (White's) queen is on the board use its position; otherwise use
    the centroid (integer-rounded mean) of all pieces.  If no pieces,
    return (0, 0).

    pieces: list of PyPiece objects with .piece_type, .color, .q, .r attrs.
    """
    if not pieces:
        return (0, 0)

    for p in pieces:
        if p.piece_type == 'queen' and p.color == 1:
            return (p.q, p.r)

    # Centroid of all pieces (deduplicated by position — use top pieces only)
    seen = set()
    qs, rs = [], []
    for p in pieces:
        pos = (p.q, p.r)
        if pos not in seen:
            seen.add(pos)
            qs.append(p.q)
            rs.append(p.r)
    return (round(sum(qs) / len(qs)), round(sum(rs) / len(rs)))


def _board_coords(game_q, game_r, offset_q, offset_r):
    """Convert game-space (q, r) to board-space indices."""
    return game_q - offset_q + CENTER, game_r - offset_r + CENTER


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def encode_board(game_state):
    """
    Encode a nokamute GameState into a (NUM_CHANNELS, BOARD_SIZE, BOARD_SIZE)
    numpy float32 array.

    Channel layout
    ---------------
    Channels 0 .. 84 — five stack layers, each 17 channels:
        layer_offset = layer * 17
        layer_offset + 0..7   : P1 piece-type one-hot
        layer_offset + 8..15  : P2 piece-type one-hot
        layer_offset + 16     : stack-height normalised by MAX_STACK_HEIGHT

    Channels 85..88 — global planes (uniform value across all spatial cells):
        85 : current player  (1.0 if P1/White, 0.0 if P2/Black)
        86 : turn number     (normalised: turn / MAX_TURNS)
        87 : P1 queen placed (1.0 / 0.0)
        88 : P2 queen placed (1.0 / 0.0)
    """
    board = np.zeros((NUM_CHANNELS, BOARD_SIZE, BOARD_SIZE), dtype=np.float32)

    pieces = game_state.pieces()
    offset_q, offset_r = _get_center_offset(pieces)

    # Group pieces by (q, r) and sort by stack_height to determine layers.
    # pieces() returns all pieces including underworld (stacked-under) pieces.
    stacks = defaultdict(list)
    for p in pieces:
        stacks[(p.q, p.r)].append(p)

    for (q, r), stack in stacks.items():
        stack.sort(key=lambda p: p.stack_height)
        bq, br = _board_coords(q, r, offset_q, offset_r)
        if not (0 <= bq < BOARD_SIZE and 0 <= br < BOARD_SIZE):
            continue

        for layer_idx, piece in enumerate(stack):
            if layer_idx >= MAX_STACK_HEIGHT:
                break
            layer_offset = layer_idx * CHANNELS_PER_LAYER
            piece_idx = PIECE_TYPE_INDEX.get(piece.piece_type, -1)
            if piece_idx < 0:
                continue

            if piece.color == 1:
                board[layer_offset + piece_idx, bq, br] = 1.0
            else:
                board[layer_offset + NUM_PIECE_TYPES + piece_idx, bq, br] = 1.0

            # Height channel: layer_idx is 0-based, so (layer_idx + 1) equals
            # the piece's 1-based stack_height for properly sorted stacks.
            board[layer_offset + 16, bq, br] = (layer_idx + 1) / MAX_STACK_HEIGHT

    # Global planes
    current_player = game_state.current_player()
    board[85, :, :] = 1.0 if current_player == 1 else 0.0
    board[86, :, :] = game_state.turn_number() / MAX_TURNS
    board[87, :, :] = 1.0 if game_state.white_queen_placed() else 0.0
    board[88, :, :] = 1.0 if game_state.black_queen_placed() else 0.0

    return board


def swap_player_channels(board):
    """
    Return a copy of *board* with P1 and P2 channels swapped for canonical form.

    Within each stack layer (17 channels per layer):
        channels 0..7  ↔  channels 8..15
    Global planes:
        channel 85 (current player) is flipped: 1.0 → 0.0, 0.0 → 1.0
        channels 87 and 88 (queen placed) are swapped
    (channel 86 — turn number — is unchanged)
    """
    out = board.copy()

    for layer in range(MAX_STACK_HEIGHT):
        base = layer * CHANNELS_PER_LAYER
        p1_slice = slice(base, base + NUM_PIECE_TYPES)
        p2_slice = slice(base + NUM_PIECE_TYPES, base + 2 * NUM_PIECE_TYPES)
        out[p1_slice], out[p2_slice] = board[p2_slice].copy(), board[p1_slice].copy()

    # Flip current-player plane
    out[85] = 1.0 - board[85]

    # Swap queen-placed planes
    out[87], out[88] = board[88].copy(), board[87].copy()

    return out


def canonical_move_ordering(moves):
    """
    Return a sorted copy of *moves* using each move's sort_key().

    sort_key() returns (move_type_idx, piece_type_idx, src_q, src_r, dst_q, dst_r)
    where move_type_idx 0 = place, 1 = move, so placements naturally sort
    before movements.
    """
    return sorted(moves, key=lambda m: m.sort_key())


def get_valid_moves_vector(game_state):
    """
    Return a binary numpy vector of shape (ACTION_SIZE,) where entry *i* is
    1.0 if the *i*-th move in canonical ordering is legal, 0.0 otherwise.

    The canonical ordering is determined by sorting legal_moves() via
    sort_key().  Index *i* simply maps to the *i*-th element in that sorted
    list.
    """
    moves = canonical_move_ordering(game_state.legal_moves())
    valids = np.zeros(ACTION_SIZE, dtype=np.float32)
    n = min(len(moves), ACTION_SIZE)
    valids[:n] = 1.0
    return valids


def decode_action(action_index, game_state, sorted_moves=None):
    """
    Map an action index back to a PyMove object.

    If *sorted_moves* is provided, use it directly (avoids re-sorting).
    Otherwise, generate and sort legal moves from the game state.
    """
    if not (0 <= action_index < ACTION_SIZE):
        raise ValueError(f"action_index {action_index} out of range [0, {ACTION_SIZE})")

    if sorted_moves is None:
        sorted_moves = canonical_move_ordering(game_state.legal_moves())
    if action_index >= len(sorted_moves):
        raise ValueError(
            f"action_index {action_index} >= number of legal moves ({len(sorted_moves)})"
        )
    return sorted_moves[action_index]
