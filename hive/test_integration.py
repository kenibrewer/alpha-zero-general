"""
Integration test for the Hive game.

Plays a short game between random players to verify the full pipeline works:
HiveGame -> HiveLogic encoding -> NNet -> MCTS -> Arena.
"""
import unittest
import sys
import os

sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
from utils import dotdict


class TestHiveIntegration(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        try:
            import escnn
            cls.escnn_available = True
        except ImportError:
            cls.escnn_available = False

    def test_random_vs_random(self):
        """Two random players can complete a game through the framework."""
        from hive.HiveGame import HiveGame
        from hive.HivePlayers import RandomPlayer

        game = HiveGame()
        rp1 = RandomPlayer(game)
        rp2 = RandomPlayer(game)

        board = game.getInitBoard()
        cur_player = 1
        moves = 0
        while game.getGameEnded(board, cur_player) == 0 and moves < 100:
            canonical = game.getCanonicalForm(board, cur_player)
            player = rp1 if cur_player == 1 else rp2
            action = player.play(canonical)
            board, cur_player = game.getNextState(board, cur_player, action)
            moves += 1

    def test_hive_pytorch_arena(self):
        """MCTS with untrained net vs random player completes without error."""
        if not self.escnn_available:
            self.skipTest("escnn not installed")

        import Arena
        from MCTS import MCTS
        from hive.HiveGame import HiveGame
        from hive.HivePlayers import RandomPlayer
        from hive.pytorch.NNet import NNetWrapper

        game = HiveGame()
        rp = RandomPlayer(game).play

        args = dotdict({'numMCTSSims': 5, 'cpuct': 1.0})
        nnet = NNetWrapper(game)
        mcts = MCTS(game, nnet, args)
        n1p = lambda x: np.argmax(mcts.getActionProb(x, temp=0))

        arena = Arena.Arena(n1p, rp, game)
        results = arena.playGames(2, verbose=False)
        print(f"Hive integration test results: {results}")
        self.assertEqual(len(results), 3)


if __name__ == '__main__':
    unittest.main()
