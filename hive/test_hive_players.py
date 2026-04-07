import unittest
import sys
import os
import numpy as np

sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from hive.HiveGame import HiveGame
from hive.HivePlayers import RandomPlayer, GreedyPlayer


class TestRandomPlayer(unittest.TestCase):

    def setUp(self):
        self.game = HiveGame()

    def test_returns_valid_action(self):
        board = self.game.getInitBoard()
        player = RandomPlayer(self.game)
        action = player.play(board)
        valids = self.game.getValidMoves(board, 1)
        self.assertEqual(valids[action], 1)

    def test_plays_multiple_turns(self):
        board = self.game.getInitBoard()
        player = RandomPlayer(self.game)
        cur_player = 1
        for _ in range(4):
            canonical = self.game.getCanonicalForm(board, cur_player)
            action = player.play(canonical)
            board, cur_player = self.game.getNextState(board, cur_player, action)
            if self.game.getGameEnded(board, cur_player) != 0:
                break


class TestGreedyPlayer(unittest.TestCase):

    def setUp(self):
        self.game = HiveGame()

    def test_returns_valid_action(self):
        board = self.game.getInitBoard()
        player = GreedyPlayer(self.game)
        action = player.play(board)
        valids = self.game.getValidMoves(board, 1)
        self.assertEqual(valids[action], 1)


if __name__ == '__main__':
    unittest.main()
