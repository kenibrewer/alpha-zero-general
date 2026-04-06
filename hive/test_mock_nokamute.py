import unittest
from hive.mock_nokamute import GameState, Move

class TestMockNokamute(unittest.TestCase):

    def test_new_game(self):
        gs = GameState()
        self.assertEqual(gs.current_player(), 1)
        self.assertEqual(gs.turn_number(), 0)
        self.assertFalse(gs.is_over())
        self.assertEqual(gs.winner(), 0)

    def test_legal_moves_initial(self):
        gs = GameState()
        moves = gs.legal_moves()
        self.assertTrue(len(moves) > 0)
        for m in moves:
            self.assertEqual(m.move_type, 'place')

    def test_apply_and_undo_move(self):
        gs = GameState()
        moves = gs.legal_moves()
        first_move = moves[0]
        gs.apply_move(first_move)
        self.assertEqual(gs.current_player(), -1)
        self.assertEqual(gs.turn_number(), 1)
        gs.undo_move()
        self.assertEqual(gs.current_player(), 1)
        self.assertEqual(gs.turn_number(), 0)

    def test_pieces_after_placement(self):
        gs = GameState()
        moves = gs.legal_moves()
        gs.apply_move(moves[0])
        pieces = gs.pieces()
        self.assertEqual(len(pieces), 1)
        piece_type, color, q, r, stack_height = pieces[0]
        self.assertEqual(color, 1)
        self.assertEqual(stack_height, 1)

    def test_clone(self):
        gs = GameState()
        moves = gs.legal_moves()
        gs.apply_move(moves[0])
        gs2 = gs.clone()
        self.assertEqual(gs2.turn_number(), gs.turn_number())
        moves2 = gs2.legal_moves()
        gs2.apply_move(moves2[0])
        self.assertEqual(gs.turn_number(), 1)
        self.assertEqual(gs2.turn_number(), 2)

    def test_game_ends_when_queen_surrounded(self):
        gs_over = GameState.from_test_state(
            pieces=[
                ('queen', 1, 0, 0, 1),
                ('ant', -1, 1, 0, 1),
                ('ant', -1, 0, 1, 1),
                ('ant', -1, -1, 1, 1),
                ('ant', -1, -1, 0, 1),
                ('spider', -1, 0, -1, 1),
                ('spider', -1, 1, -1, 1),
            ],
            current_player=1,
            queen_placed={1: True, -1: True},
        )
        self.assertTrue(gs_over.is_over())
        self.assertEqual(gs_over.winner(), -1)

    def test_from_uhp_string(self):
        gs = GameState("Base+MLP;InProgress;White[1];wQ")
        self.assertEqual(gs.turn_number(), 1)
        pieces = gs.pieces()
        self.assertEqual(len(pieces), 1)

if __name__ == '__main__':
    unittest.main()
