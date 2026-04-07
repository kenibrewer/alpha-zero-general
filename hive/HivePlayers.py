import numpy as np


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
        candidates = []
        for a in range(self.game.getActionSize()):
            if valids[a] == 0:
                continue
            next_board, _ = self.game.getNextState(board, 1, a)
            # Use piece count difference as a simple heuristic
            p1_count = np.sum(next_board[:8] > 0)
            p2_count = np.sum(next_board[8:16] > 0)
            score = p1_count - p2_count
            candidates.append((score, a))
        candidates.sort(reverse=True)
        return candidates[0][1]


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
