"""
Pure-Python mock of the nokamute-python API.

Implements a simplified Hive game (placement only, no movement rules)
sufficient to test encoding, Game interface, and neural network without
requiring Rust bindings.
"""

import copy
import random

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

PIECE_TYPES = ['queen', 'beetle', 'grasshopper', 'ant', 'spider',
               'mosquito', 'ladybug', 'pillbug']

STARTING_HAND = {
    'queen': 1,
    'beetle': 2,
    'grasshopper': 3,
    'ant': 3,
    'spider': 2,
    'mosquito': 1,
    'ladybug': 1,
    'pillbug': 1,
}

HEX_NEIGHBORS = [(1, 0), (-1, 0), (0, 1), (0, -1), (1, -1), (-1, 1)]


# ---------------------------------------------------------------------------
# Move
# ---------------------------------------------------------------------------

class Move:
    """Represents a single Hive move (placement only in this mock)."""

    def __init__(self, move_type, piece_type, dest_q, dest_r,
                 source_q=None, source_r=None):
        self.move_type = move_type    # 'place' or 'move'
        self.piece_type = piece_type
        self.dest_q = dest_q
        self.dest_r = dest_r
        self.source_q = source_q
        self.source_r = source_r

    def sort_key(self):
        return (self.move_type, self.piece_type,
                self.dest_q, self.dest_r,
                self.source_q or 0, self.source_r or 0)

    def __repr__(self):
        return (f"Move(type={self.move_type}, piece={self.piece_type}, "
                f"dest=({self.dest_q},{self.dest_r}))")

    def __eq__(self, other):
        if not isinstance(other, Move):
            return False
        return self.sort_key() == other.sort_key()

    def __hash__(self):
        return hash(self.sort_key())


# ---------------------------------------------------------------------------
# GameState
# ---------------------------------------------------------------------------

class GameState:
    """
    Simplified Hive game state — placement only, no movement.

    pieces on board: list of (piece_type, color, q, r, stack_height)
    color: 1 = White (first player), -1 = Black (second player)
    """

    def __init__(self, uhp_string=None):
        # Board: dict mapping (q, r) -> list of (piece_type, color, stack_height)
        # (stack grows upward; index 0 = bottom)
        self._board = {}          # (q, r) -> [(piece_type, color)]
        self._turn = 0            # number of moves played
        self._history = []        # list of Move objects (for undo)
        self._queen_placed = {1: False, -1: False}
        self._game_over = False
        self._winner = 0

        if uhp_string is not None:
            self._parse_uhp(uhp_string)

    # ------------------------------------------------------------------
    # Class methods
    # ------------------------------------------------------------------

    @classmethod
    def from_test_state(cls, pieces, current_player, queen_placed):
        """Create a GameState directly from a test fixture."""
        gs = cls.__new__(cls)
        gs._board = {}
        gs._history = []
        gs._game_over = False
        gs._winner = 0
        gs._queen_placed = dict(queen_placed)

        # Compute turn from number of pieces
        gs._turn = len(pieces)
        # Adjust parity so current_player matches
        # Player 1 moves on even turns, player -1 on odd turns.
        if current_player == 1 and gs._turn % 2 != 0:
            gs._turn += 1
        elif current_player == -1 and gs._turn % 2 == 0:
            gs._turn += 1

        for piece_type, color, q, r, stack_height in pieces:
            key = (q, r)
            if key not in gs._board:
                gs._board[key] = []
            # stack_height records how deep — push that many entries
            for _ in range(stack_height):
                gs._board[key].append((piece_type, color))

        gs._update_game_over()
        return gs

    # ------------------------------------------------------------------
    # UHP parsing (subset)
    # ------------------------------------------------------------------

    _UHP_PIECE_MAP = {
        'wQ': ('queen', 1),   'bQ': ('queen', -1),
        'wB1': ('beetle', 1), 'wB2': ('beetle', 1),
        'bB1': ('beetle', -1),'bB2': ('beetle', -1),
        'wG1': ('grasshopper', 1), 'wG2': ('grasshopper', 1),
        'wG3': ('grasshopper', 1),
        'bG1': ('grasshopper', -1), 'bG2': ('grasshopper', -1),
        'bG3': ('grasshopper', -1),
        'wA1': ('ant', 1), 'wA2': ('ant', 1), 'wA3': ('ant', 1),
        'bA1': ('ant', -1), 'bA2': ('ant', -1), 'bA3': ('ant', -1),
        'wS1': ('spider', 1), 'wS2': ('spider', 1),
        'bS1': ('spider', -1), 'bS2': ('spider', -1),
        'wM':  ('mosquito', 1),  'bM':  ('mosquito', -1),
        'wL':  ('ladybug', 1),   'bL':  ('ladybug', -1),
        'wP':  ('pillbug', 1),   'bP':  ('pillbug', -1),
    }

    # Map UHP direction to axial offset from reference piece
    _UHP_DIR = {
        'NW': (-1, 1), 'NE': (0, 1),
        'E':  (1, 0),  'SE': (1, -1),
        'SW': (0, -1), 'W':  (-1, 0),
        '/':  (-1, 1), '\\': (1, -1), '-': None,  # fallback
    }

    def _parse_uhp(self, uhp_string):
        """
        Very minimal UHP parser.  Handles the subset needed for the test:
            "Base+MLP;InProgress;White[1];wQ"
        Tokens after the 3rd semicolon are move records.
        First move is always placed at (0,0).
        """
        parts = uhp_string.split(';')
        # parts[0] = game type, parts[1] = state, parts[2] = turn info
        # parts[3:] = move history
        move_tokens = parts[3:] if len(parts) > 3 else []

        q, r = 0, 0
        for i, token in enumerate(move_tokens):
            token = token.strip()
            if not token or token == 'pass':
                self._turn += 1
                continue

            # First token in history: place at (0,0)
            if i == 0:
                piece_info = self._UHP_PIECE_MAP.get(token)
                if piece_info:
                    piece_type, color = piece_info
                    self._board[(0, 0)] = [(piece_type, color)]
                    self._queen_placed[color] = (piece_type == 'queen')
            else:
                # For simplicity in this mock, parse only simple adjacent placements
                # "wQ wA1-" style not needed for current tests — skip
                pass
            self._turn += 1

        self._update_game_over()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def current_player(self):
        """Return 1 (White) or -1 (Black)."""
        return 1 if self._turn % 2 == 0 else -1

    def turn_number(self):
        """Return the number of moves played so far."""
        return self._turn

    def is_over(self):
        return self._game_over

    def winner(self):
        """Return 1, -1, or 0 (no winner yet / draw)."""
        return self._winner

    def pieces(self):
        """
        Return a list of (piece_type, color, q, r, stack_height) for every
        occupied stack on the board.  The top piece's type/color is reported.
        """
        result = []
        for (q, r), stack in self._board.items():
            if not stack:
                continue
            top_type, top_color = stack[-1]
            result.append((top_type, top_color, q, r, len(stack)))
        return result

    def legal_moves(self):
        """Return a sorted list of legal placement Move objects."""
        if self._game_over:
            return []

        player = self.current_player()
        hand = self._remaining_hand(player)
        if not hand:
            return []

        # Must place queen by 4th turn (turn index 6/7 for each player)
        # Player 1 plays on turns 0, 2, 4, 6, ... → their 4th move is at turn 6
        # Player -1 plays on turns 1, 3, 5, 7, ... → their 4th move is at turn 7
        player_turn_count = self._player_turn_count(player)
        must_place_queen = (player_turn_count >= 3 and
                            not self._queen_placed[player] and
                            'queen' in hand)
        if must_place_queen:
            available_types = ['queen']
        else:
            available_types = sorted(hand.keys())

        placement_hexes = self._valid_placement_hexes(player)
        moves = []
        for pt in available_types:
            for (q, r) in placement_hexes:
                moves.append(Move('place', pt, q, r))

        moves.sort(key=lambda m: m.sort_key())
        return moves

    def apply_move(self, move):
        """Apply a move, mutating state in place."""
        if move.move_type == 'place':
            player = self.current_player()
            key = (move.dest_q, move.dest_r)
            if key not in self._board:
                self._board[key] = []
            self._board[key].append((move.piece_type, player))
            if move.piece_type == 'queen':
                self._queen_placed[player] = True
        self._history.append(move)
        self._turn += 1
        self._update_game_over()

    def undo_move(self):
        """Undo the last move."""
        if not self._history:
            return
        move = self._history.pop()
        self._turn -= 1
        self._game_over = False
        self._winner = 0

        if move.move_type == 'place':
            key = (move.dest_q, move.dest_r)
            if key in self._board and self._board[key]:
                piece_type, color = self._board[key].pop()
                if not self._board[key]:
                    del self._board[key]
                # Revert queen placement flag if needed
                if piece_type == 'queen':
                    # Only revert if no other queen of this color is on board
                    still_has_queen = any(
                        pt == 'queen' and c == color
                        for stack in self._board.values()
                        for pt, c in stack
                    )
                    if not still_has_queen:
                        self._queen_placed[color] = False

        # Recompute game-over from current state
        self._update_game_over()

    def clone(self):
        """Return a deep copy of this GameState."""
        gs = GameState.__new__(GameState)
        gs._board = {k: list(v) for k, v in self._board.items()}
        gs._turn = self._turn
        gs._history = list(self._history)
        gs._queen_placed = dict(self._queen_placed)
        gs._game_over = self._game_over
        gs._winner = self._winner
        return gs

    def evaluate(self):
        """
        Simple heuristic: difference in number of neighbors around each queen.
        Negative = bad for current player.
        """
        score = 0
        for (q, r), stack in self._board.items():
            if not stack:
                continue
            top_type, top_color = stack[-1]
            if top_type == 'queen':
                neighbors_occupied = sum(
                    1 for dq, dr in HEX_NEIGHBORS
                    if (q + dq, r + dr) in self._board
                )
                score -= top_color * neighbors_occupied
        return score * self.current_player()

    def best_move(self, depth=1):
        """Return a move using a shallow minimax search (depth=1 by default)."""
        moves = self.legal_moves()
        if not moves:
            return None
        best = None
        best_score = float('-inf')
        for m in moves:
            self.apply_move(m)
            score = -self.evaluate()
            self.undo_move()
            if score > best_score:
                best_score = score
                best = m
        return best

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _remaining_hand(self, player):
        """Return dict of piece_type -> count remaining for player."""
        used = {}
        for stack in self._board.values():
            for pt, c in stack:
                if c == player:
                    used[pt] = used.get(pt, 0) + 1
        hand = {}
        for pt, total in STARTING_HAND.items():
            remaining = total - used.get(pt, 0)
            if remaining > 0:
                hand[pt] = remaining
        return hand

    def _player_turn_count(self, player):
        """How many turns has this player taken so far (0-indexed)."""
        return sum(1 for m in self._history
                   if (self._turn - len(self._history) +
                       self._history.index(m)) % 2 == (0 if player == 1 else 1))

    def _all_occupied(self):
        return set(self._board.keys())

    def _neighbors(self, q, r):
        return [(q + dq, r + dr) for dq, dr in HEX_NEIGHBORS]

    def _valid_placement_hexes(self, player):
        """
        Return valid hexes for placing a piece for `player`.
        - If board is empty: (0, 0).
        - First opponent move: any hex adjacent to existing piece.
        - Otherwise: adjacent to a friendly piece and NOT adjacent to an enemy piece.
        """
        occupied = self._all_occupied()

        if not occupied:
            return [(0, 0)]

        # Friendly and enemy occupied sets
        friendly = set()
        enemy = set()
        for (q, r), stack in self._board.items():
            if not stack:
                continue
            _, color = stack[-1]
            if color == player:
                friendly.add((q, r))
            else:
                enemy.add((q, r))

        # If no friendly pieces yet (second overall turn), place adjacent to any piece
        if not friendly:
            candidates = set()
            for (q, r) in occupied:
                for nq, nr in self._neighbors(q, r):
                    if (nq, nr) not in occupied:
                        candidates.add((nq, nr))
            return sorted(candidates)

        # Normal placement: adjacent to friendly, not adjacent to enemy
        adjacent_to_friendly = set()
        for (q, r) in friendly:
            for nq, nr in self._neighbors(q, r):
                if (nq, nr) not in occupied:
                    adjacent_to_friendly.add((nq, nr))

        adjacent_to_enemy = set()
        for (q, r) in enemy:
            for nq, nr in self._neighbors(q, r):
                adjacent_to_enemy.add((nq, nr))

        candidates = adjacent_to_friendly - adjacent_to_enemy
        return sorted(candidates)

    def _update_game_over(self):
        """Check if any queen is surrounded; update _game_over and _winner."""
        white_queen_surrounded = False
        black_queen_surrounded = False

        for (q, r), stack in self._board.items():
            if not stack:
                continue
            top_type, top_color = stack[-1]
            if top_type != 'queen':
                continue
            neighbors = self._neighbors(q, r)
            if all(n in self._board for n in neighbors):
                if top_color == 1:
                    white_queen_surrounded = True
                else:
                    black_queen_surrounded = True

        if white_queen_surrounded or black_queen_surrounded:
            self._game_over = True
            if white_queen_surrounded and black_queen_surrounded:
                self._winner = 0  # draw
            elif white_queen_surrounded:
                self._winner = -1
            else:
                self._winner = 1
        else:
            self._game_over = False
            self._winner = 0


# ---------------------------------------------------------------------------
# Module-level function
# ---------------------------------------------------------------------------

def generate_games(num_games, search_depth=1):
    """
    Play `num_games` self-play games using best_move() and return a list of
    (board_history, outcome) tuples where outcome is 1, -1, or 0.
    """
    results = []
    for _ in range(num_games):
        gs = GameState()
        history = []
        max_turns = 200
        while not gs.is_over() and gs.turn_number() < max_turns:
            move = gs.best_move(depth=search_depth)
            if move is None:
                break
            history.append(gs.clone())
            gs.apply_move(move)
        results.append((history, gs.winner()))
    return results
