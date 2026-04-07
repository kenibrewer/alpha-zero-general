# Hive (Base+MLP) for Alpha Zero General

Implementation of the board game [Hive](https://en.wikipedia.org/wiki/Hive_(game)) (tournament variant with Mosquito, Ladybug, and Pillbug expansions) for the alpha-zero-general framework.

## Architecture

- **Game engine**: [nokamute](https://github.com/kenibrewer/nokamute) (Rust, via PyO3 bindings)
- **Neural network**: D6 group-equivariant CNN using [escnn](https://github.com/QUVA-Lab/escnn) — exploits the hexagonal symmetry of Hive
- **Board encoding**: 89 channels × 55×55 axial hex grid (5 stack layers × 17 channels + 4 global)
- **Action space**: 6144 (indexed canonical legal moves per position)

## Setup

```bash
# Install nokamute Python bindings (requires Rust toolchain)
git clone https://github.com/kenibrewer/nokamute
cd nokamute
git checkout add-python-bindings
pip install maturin
maturin develop --features python

# Install Python dependencies
pip install torch escnn tqdm numpy
# For bootstrap data: pip install datasets
```

## Training

```bash
# From scratch
python -m hive.main

# With bootstrap pretraining from human games
python -m hive.HiveBootstrap --output bootstrap_examples.pkl --max-games 10000
python -m hive.main --bootstrap bootstrap_examples.pkl

# Resume from checkpoint
python -m hive.main --load-model
```

## Files

| File | Description |
|------|-------------|
| `HiveGame.py` | `Game` subclass — state registry bridges numpy boards to nokamute |
| `HiveLogic.py` | Board encoding (89×55×55), action space mapping |
| `HivePlayers.py` | Random, Greedy, and Human players |
| `HiveBootstrap.py` | Downloads HuggingFace dataset, generates supervised pretraining data |
| `pytorch/HiveNNet.py` | D6-equivariant neural network (escnn) |
| `pytorch/NNet.py` | `NeuralNet` wrapper for train/predict/save/load |
| `main.py` | Training entry point |

## Testing

```bash
# All hive tests (requires nokamute + escnn)
python -m pytest hive/ -v

# Without escnn (neural net tests will skip)
python -m pytest hive/test_hive_logic.py hive/test_hive_game.py hive/test_hive_players.py hive/test_hive_bootstrap.py -v
```
