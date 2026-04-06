# Hive Game Integration — Design Spec

## Overview

Add support for the board game Hive (Base + MLP tournament variant) to alpha-zero-general, using a D6 group-equivariant neural network architecture and a Rust-based engine (nokamute) for fast game logic via Python bindings.

## Two-Repo Structure

### Repo 1: nokamute fork (separate repository)

Fork of [edre/nokamute](https://github.com/edre/nokamute). Adds a PyO3 Python binding layer.

**New code:** A `nokamute-py` crate in a `python/` directory (or Cargo feature), built with maturin and pip-installable.

**Python API:**

```python
import nokamute

# Game state
game = nokamute.GameState()              # New game
game = nokamute.GameState(uhp_string)    # From UHP game string
game_copy = game.clone()

# Core game logic
moves = game.legal_moves()               # List of Move objects
game.apply_move(move)                    # Mutates state
game.undo_move()                         # Undo last move

# Status
game.is_over()          # bool
game.winner()           # 1, -1, or 0 (draw)
game.current_player()   # 1 or -1
game.turn_number()      # int

# Board inspection (for tensor encoding)
game.pieces()           # List of (piece_type, color, q, r, stack_height)

# Bootstrap support
game.evaluate()         # float, nokamute's heuristic evaluation
game.best_move(depth)   # Move, from nokamute's alpha-beta search

# Bulk game generation
nokamute.generate_games(num_games, search_depth)
# Returns list of (moves_list, evaluations_list) tuples
```

Piece positions are returned in axial coordinates (q, r) directly, avoiding coordinate conversion on the Python side.

### Repo 2: alpha-zero-general (this repository)

New `hive/` directory following existing game patterns. Depends on the `nokamute-python` pip package.

## Game Variant

**Base + MLP tournament set.** Pieces per side (14 total, 28 in game):

| Piece | Count | 
|-------|-------|
| Queen Bee | 1 |
| Beetle | 2 |
| Grasshopper | 3 |
| Soldier Ant | 3 |
| Spider | 2 |
| Mosquito | 1 |
| Ladybug | 1 |
| Pillbug | 1 |

## Board Encoding

### Grid

55x55 axial hex coordinate grid. This is the exact provable bound:

- 28 pieces in a connected cluster have maximum diameter 27 (straight line).
- An ant/mosquito moving to a perimeter hex can reach at most hex distance 27 from the queen.
- In axial coordinates, hex distance ≤ 27 implies |q| ≤ 27 and |r| ≤ 27.
- Grid: queen centered at (27, 27), indices 0–54 in both axes. No position can exceed this.

### Re-centering

Translate all piece positions so the queen sits at grid coordinate (27, 27). Before the queen is placed, center on the centroid of all placed pieces.

### Channel Planes

**Per stack layer (5 layers, max height 5):**

| Channels | Content |
|----------|---------|
| 8 | Player 1 piece types (Queen, Beetle, Grasshopper, Ant, Spider, Mosquito, Ladybug, Pillbug) — binary one-hot |
| 8 | Player 2 piece types — same encoding |
| 1 | Stack height at this position (normalized: value/5) |

17 planes × 5 stack layers = 85 channels.

**Global planes (broadcast across entire grid):**

| Channels | Content |
|----------|---------|
| 1 | Current player (all 1s or all 0s) |
| 1 | Turn number (normalized) |
| 1 | Player 1 queen placed (binary) |
| 1 | Player 2 queen placed (binary) |

**Total: 89 input channels.** Tensor shape: `(89, 55, 55)`.

### Canonicalization

`getCanonicalForm` flips piece ownership so the current player is always encoded as "Player 1." Same pattern as existing games in the repo.

## Action Space

**Indexed legal move list** approach with fixed upper bound of **6,144** actions.

At each state:
1. nokamute generates the legal move list (typically 20–200 moves, rarely exceeding ~1,000)
2. Moves are sorted by a canonical ordering: `(move_type, piece_type, source_q, source_r, dest_q, dest_r)`
3. Each sorted move maps to index 0..N
4. `getValidMoves()` returns a binary mask of size 6,144
5. The policy head outputs logits of size 6,144, masked by valid moves before softmax

**Symmetry in actions:** When a D6 transform is applied to the board encoding, the same transform is applied to move coordinates before re-sorting, so the canonical index mapping is equivariant with the board representation.

## Neural Network Architecture

**Framework:** PyTorch + [escnn](https://github.com/QUVA-Lab/escnn) for D6-equivariant layers.

### Why Equivariant

Hive's hex grid has D6 symmetry: 6-fold rotational symmetry (60° rotations) and 6 mirror axes, giving 12 total symmetry elements. A D6-equivariant network:

- Cannot produce different evaluations for symmetrically equivalent positions (hard structural guarantee)
- Needs ~12× less training data to learn what a standard CNN would need to learn from data augmentation
- Has lower inference cost than symmetry-averaging at test time (which would require 12 forward passes)

### Architecture

**Input:** `(89, 55, 55)` tensor, lifted into an escnn geometric tensor on the D6 group.

**Trunk (shared):**
- 1 equivariant lifting convolution: 89 input channels → 128 feature channels over 12-element D6 group → `(128, 12, 55, 55)`
- 10 residual blocks, each:
  - D6-equivariant Conv (3×3 hex kernel, 7 points: 6 neighbors + center) → BatchNorm → ReLU
  - D6-equivariant Conv (3×3 hex kernel) → BatchNorm
  - Skip connection → ReLU

**Policy head:**
- 1 equivariant Conv (1×1) → BatchNorm → ReLU
- Pool over group dimension (12 → 1), yielding `(channels, 55, 55)`
- Flatten → FC → 6,144 output
- Softmax (masked by valid moves)

**Value head:**
- 1 equivariant Conv (1×1) → BatchNorm → ReLU
- Pool over group dimension → global average pool over spatial dimensions
- FC (256) → ReLU → FC (1) → tanh

**Parameters:** ~5–8M estimated.

### Symmetry Handling

`getSymmetries()` returns **only the identity transform** (no data augmentation). All symmetry exploitation is structural via the equivariant architecture. This avoids redundant training examples and keeps the training pipeline simple.

## Training Pipeline

### Phase 1: Bootstrap (Supervised Pretraining)

**Data source:** [rhstephens/hive-player-games](https://huggingface.co/datasets/rhstephens/hive-player-games) — ~140k human games from BoardGameArena and BoardSpace.

**Process:**
1. Download dataset via HuggingFace `datasets` library
2. Filter to Base+MLP games (UHP strings starting with `Base+MLP;`)
3. For each game, replay the move sequence through nokamute:
   - At each position, record: board state tensor, the move actually played, game outcome (+1/−1)
4. Train the neural network supervised:
   - Policy target: human's move choice (cross-entropy loss)
   - Value target: game outcome, +1 for winner's positions, −1 for loser's (MSE loss)
5. Train until convergence (~20–50 epochs)

**Goal:** The pretrained network needs to be "not random" — even weak priors dramatically improve early MCTS exploration compared to uniform random.

### Phase 2: AlphaZero Self-Play

Standard `Coach.learn()` loop, starting from the bootstrap checkpoint.

```python
args = {
    'numIters': 500,
    'numEps': 50,
    'tempThreshold': 20,
    'updateThreshold': 0.55,
    'numMCTSSims': 100,
    'arenaCompare': 30,
    'cpuct': 1.5,
    'checkpoint': './temp/hive/',
    'load_model': True,
    'load_folder_file': ('./temp/hive/', 'bootstrap.pth.tar'),
    'numItersForTrainExamplesHistory': 20,
}
```

**Parameter rationale:**
- `numEps=50`: Hive episodes are expensive due to high branching factor and larger network
- `numMCTSSims=100`: Hive's branching factor (~30–200 legal moves) needs more simulations for MCTS to produce useful policy targets
- `cpuct=1.5`: Higher exploration constant to prevent MCTS from collapsing to narrow move choices in the large action space
- `updateThreshold=0.55`: With only 30 arena games, a lower threshold reduces noise in model acceptance decisions

## File Structure

```
hive/
├── HiveGame.py          # Game subclass — delegates to nokamute-python
├── HiveLogic.py         # Board encoding/decoding (pieces ↔ 89×55×55 tensor)
├── HivePlayers.py       # RandomPlayer, GreedyPlayer, HumanPlayer
├── HiveBootstrap.py     # Download HF dataset, replay games, produce training examples
├── pytorch/
│   ├── NNet.py          # NNetWrapper — train/predict/checkpoint interface
│   └── HiveNNet.py      # D6-equivariant residual network (escnn)
└── README.md
```

**Responsibility split:**

- **HiveGame.py** — Thin wrapper implementing the `Game` abstract class. Delegates to nokamute for `getNextState`, `getValidMoves`, `getGameEnded`. Calls `HiveLogic` for tensor encoding. `getSymmetries` returns identity only.
- **HiveLogic.py** — Converts between nokamute's piece list `(piece_type, color, q, r, stack_height)` and the `(89, 55, 55)` tensor. Handles re-centering on queen. Owns the canonical action index mapping (sort legal moves → indices).
- **HivePlayers.py** — `RandomPlayer` (uniform over legal moves), `GreedyPlayer` (uses nokamute's `evaluate()`), `HumanPlayer` (interactive console input).
- **HiveBootstrap.py** — Standalone script: downloads HuggingFace dataset, filters to Base+MLP, replays via nokamute, outputs training examples in Coach-compatible format.
- **pytorch/NNet.py** — `NNetWrapper(NeuralNet)` implementing `train`, `predict`, `save_checkpoint`, `load_checkpoint`.
- **pytorch/HiveNNet.py** — The escnn D6-equivariant model (separate from wrapper for independent architecture iteration).

## Dependencies

**New Python dependencies:**
- `nokamute-python` (from the fork, pip-installable via maturin)
- `escnn` (equivariant neural network library, PyTorch-based)
- `datasets` (HuggingFace, for bootstrap data loading)

**Existing dependencies used:**
- `torch` (already in requirements.txt)
- `numpy`, `tqdm`, `coloredlogs` (already in requirements.txt)
