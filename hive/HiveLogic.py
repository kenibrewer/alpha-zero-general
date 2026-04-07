"""
HiveLogic.py — Board encoding constants and encoder for the Hive game.

Converts nokamute GameState objects to numpy tensors and provides the
canonical action-index mapping for use with alpha-zero-general.
"""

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
CHANNELS_PER_LAYER = 17   # 8 P1 types + 8 P2 types + 1 height
NUM_CHANNELS = 89         # 17 * 5 + 4 global planes
ACTION_SIZE = 6144        # 8 piece types × 768 compact positions (32 × 24)
MAX_TURNS = 200

# Compact action grid dimensions (action board, NOT the encode board)
_ACT_Q_SIZE = 32          # q ranges from -16 to +15 (game-space, relative to center)
_ACT_R_SIZE = 24          # r ranges from -12 to +11
_ACT_Q_OFFSET = 16        # add to game-space q to get compact index
_ACT_R_OFFSET = 12        # add to game-space r to get compact index


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _get_center_offset(pieces):
    """
    Return (q, r) centering position.

    If P1's queen is on the board use its position; otherwise use the centroid
    (integer-rounded mean) of all pieces.  If the board is empty return (0, 0).
    """
    if not pieces:
        return (0, 0)

    # pieces is a list of (piece_type, color, q, r, stack_height)
    for piece_type, color, q, r, _height in pieces:
        if piece_type == 'queen' and color == 1:
            return (q, r)

    # Centroid of all pieces
    qs = [p[2] for p in pieces]
    rs = [p[3] for p in pieces]
    return (round(sum(qs) / len(qs)), round(sum(rs) / len(rs)))


def _board_coords(game_q, game_r, offset_q, offset_r):
    """Convert game-space (q, r) to board-space indices."""
    return game_q - offset_q + CENTER, game_r - offset_r + CENTER


def _move_to_action_index(move, offset_q, offset_r):
    """
    Map a Move to an action index in [0, ACTION_SIZE).

    Uses the compact action grid (_ACT_Q_SIZE × _ACT_R_SIZE) centred on
    offset_q / offset_r.  Returns -1 if the move falls outside the grid.
    """
    piece_idx = PIECE_TYPE_INDEX.get(move.piece_type)
    if piece_idx is None:
        return -1

    # Convert to compact-grid coordinates (relative to centering offset)
    q_rel = move.dest_q - offset_q
    r_rel = move.dest_r - offset_r
    q_compact = q_rel + _ACT_Q_OFFSET
    r_compact = r_rel + _ACT_R_OFFSET

    if not (0 <= q_compact < _ACT_Q_SIZE and 0 <= r_compact < _ACT_R_SIZE):
        return -1

    return piece_idx * (_ACT_Q_SIZE * _ACT_R_SIZE) + q_compact * _ACT_R_SIZE + r_compact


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
                                 (value = (layer_index + 1) / MAX_STACK_HEIGHT
                                  when a piece occupies this layer)

    Channels 85..88 — global planes (uniform value across all spatial cells):
        85 : current player  (1.0 if P1, 0.0 if P2)
        86 : turn number     (normalised: turn / MAX_TURNS)
        87 : P1 queen placed (1.0 / 0.0)
        88 : P2 queen placed (1.0 / 0.0)
    """
    board = np.zeros((NUM_CHANNELS, BOARD_SIZE, BOARD_SIZE), dtype=np.float32)

    pieces = game_state.pieces()            # (type, color, q, r, stack_height) — top piece only
    offset_q, offset_r = _get_center_offset(pieces)

    # Access the raw board dict to iterate over every stack layer.
    # GameState stores _board as {(q, r): [(piece_type, color), ...]} (bottom to top).
    raw_board = game_state._board

    for (q, r), stack in raw_board.items():
        if not stack:
            continue
        bq, br = _board_coords(q, r, offset_q, offset_r)
        if not (0 <= bq < BOARD_SIZE and 0 <= br < BOARD_SIZE):
            continue  # piece is off the encoded board — should not happen in practice

        total_height = len(stack)
        for layer_idx, (piece_type, color) in enumerate(stack):
            layer_offset = layer_idx * CHANNELS_PER_LAYER
            piece_idx = PIECE_TYPE_INDEX.get(piece_type, -1)
            if piece_idx < 0:
                continue

            if color == 1:
                board[layer_offset + piece_idx, bq, br] = 1.0
            else:
                board[layer_offset + 8 + piece_idx, bq, br] = 1.0

            # Height channel: normalised depth at this layer
            board[layer_offset + 16, bq, br] = (layer_idx + 1) / MAX_STACK_HEIGHT

    # Global planes
    current_player = game_state.current_player()
    board[85, :, :] = 1.0 if current_player == 1 else 0.0
    board[86, :, :] = game_state.turn_number() / MAX_TURNS

    queen_placed = game_state._queen_placed
    board[87, :, :] = 1.0 if queen_placed.get(1, False) else 0.0
    board[88, :, :] = 1.0 if queen_placed.get(-1, False) else 0.0

    return board


def swap_player_channels(board):
    """
    Return a copy of `board` with P1 and P2 channels swapped for canonical form.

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
    Return a sorted copy of `moves` using each move's sort_key().

    This gives a deterministic, canonical ordering independent of the order
    in which moves were generated.  'place' moves sort before 'move' moves
    because 'move' > 'place' alphabetically and sort_key() starts with
    move_type — wait, 'move' < 'place' alphabetically, so 'move' sorts first.

    Correct order per the tests: 'place' before 'move'.  sort_key() starts
    with move_type string.  Since 'move' < 'place' lexicographically, we need
    a custom key that puts 'place' first, or we rely on the fact that sort_key
    already sorts 'move' < 'place' … but the test expects 'place' first.

    Implementation: sort by (move_type != 'place', rest_of_key) so that
    placements always come before movements.
    """
    def _key(m):
        # Put placements before movements, then sort by the canonical sort_key
        type_priority = 0 if m.move_type == 'place' else 1
        return (type_priority,) + m.sort_key()[1:]  # drop move_type, use rest

    return sorted(moves, key=_key)


def get_valid_moves_vector(game_state):
    """
    Return a binary numpy vector of shape (ACTION_SIZE,) where entry i is 1.0
    if the i-th canonical action is legal, 0.0 otherwise.
    """
    valids = np.zeros(ACTION_SIZE, dtype=np.float32)

    pieces = game_state.pieces()
    offset_q, offset_r = _get_center_offset(pieces)

    for move in game_state.legal_moves():
        idx = _move_to_action_index(move, offset_q, offset_r)
        if 0 <= idx < ACTION_SIZE:
            valids[idx] = 1.0

    return valids


def decode_action(action_index, game_state):
    """
    Map an action index back to a Move object in game-space coordinates.

    Only placement moves are supported in this implementation (the mock
    nokamute backend only generates placement moves).
    """
    from hive.mock_nokamute import Move

    if not (0 <= action_index < ACTION_SIZE):
        raise ValueError(f"action_index {action_index} out of range [0, {ACTION_SIZE})")

    piece_idx = action_index // (_ACT_Q_SIZE * _ACT_R_SIZE)
    remainder = action_index % (_ACT_Q_SIZE * _ACT_R_SIZE)
    q_compact = remainder // _ACT_R_SIZE
    r_compact = remainder % _ACT_R_SIZE

    piece_type = PIECE_TYPES[piece_idx]
    q_rel = q_compact - _ACT_Q_OFFSET
    r_rel = r_compact - _ACT_R_OFFSET

    # Convert back to game-space using the centering offset
    pieces = game_state.pieces()
    offset_q, offset_r = _get_center_offset(pieces)
    dest_q = q_rel + offset_q
    dest_r = r_rel + offset_r

    return Move('place', piece_type, dest_q=dest_q, dest_r=dest_r)
