import numpy as np

from hive.HiveLogic import NUM_PIECE_TYPES


class RandomPlayer:
    def __init__(self, game):
        self.game = game

    def play(self, board):
        valids = self.game.getValidMoves(board, 1)
        valid_indices = np.where(valids == 1)[0]
        return np.random.choice(valid_indices)


class GreedyPlayer:
    def __init__(self, game):
        self.game = game

    def play(self, board):
        valids = self.game.getValidMoves(board, 1)
        valid_actions = np.where(valids == 1)[0]
        best_score, best_action = float('-inf'), valid_actions[0]
        for a in valid_actions:
            next_board, _ = self.game.getNextState(board, 1, a)
            p1_count = np.sum(next_board[:NUM_PIECE_TYPES] > 0)
            p2_count = np.sum(next_board[NUM_PIECE_TYPES:2 * NUM_PIECE_TYPES] > 0)
            score = p1_count - p2_count
            if score > best_score:
                best_score, best_action = score, a
        return best_action


class HumanPlayer:
    def __init__(self, game):
        self.game = game

    def play(self, board):
        valids = self.game.getValidMoves(board, 1)
        valid_indices = np.where(valids == 1)[0]
        print(f"Valid actions: {valid_indices}")
        while True:
            try:
                action = int(input("Enter action index: "))
                if valids[action] == 1:
                    return action
                print("Invalid action. Try again.")
            except (ValueError, IndexError):
                print("Please enter a valid integer.")
