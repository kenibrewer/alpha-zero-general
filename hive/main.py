"""
Training entry point for Hive AlphaZero.

Usage:
    python -m hive.main                          # Train from scratch
    python -m hive.main --load-model              # Resume from checkpoint
    python -m hive.main --bootstrap data.pkl      # Pretrain from bootstrap data
"""
import logging
import os
import sys
from pickle import Unpickler

import coloredlogs

sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from Coach import Coach
from hive.HiveGame import HiveGame
from hive.pytorch.NNet import NNetWrapper as NNet
from utils import dotdict

log = logging.getLogger(__name__)
coloredlogs.install(level='INFO')

args = dotdict({
    'numIters': 1000,
    'numEps': 50,
    'tempThreshold': 15,
    'updateThreshold': 0.6,
    'maxlenOfQueue': 200000,
    'numMCTSSims': 25,
    'arenaCompare': 40,
    'cpuct': 1,

    'checkpoint': './hive_checkpoint/',
    'load_model': False,
    'load_folder_file': ('./hive_checkpoint/', 'best.pth.tar'),
    'numItersForTrainExamplesHistory': 20,
})


def main():
    import argparse
    parser = argparse.ArgumentParser(description='Train Hive AlphaZero')
    parser.add_argument('--load-model', action='store_true',
                        help='Load model from checkpoint')
    parser.add_argument('--bootstrap', type=str, default=None,
                        help='Path to bootstrap examples pickle file')
    cli_args = parser.parse_args()

    if cli_args.load_model:
        args.load_model = True

    log.info('Loading HiveGame...')
    game = HiveGame()

    log.info('Loading neural network...')
    nnet = NNet(game)

    if args.load_model:
        log.info('Loading checkpoint "%s/%s"...',
                 args.load_folder_file[0], args.load_folder_file[1])
        nnet.load_checkpoint(args.load_folder_file[0], args.load_folder_file[1])

    log.info('Loading the Coach...')
    coach = Coach(game, nnet, args)

    if args.load_model:
        log.info("Loading 'trainExamples' from file...")
        coach.loadTrainExamples()

    if cli_args.bootstrap:
        log.info('Loading bootstrap examples from %s...', cli_args.bootstrap)
        with open(cli_args.bootstrap, 'rb') as f:
            bootstrap_examples = Unpickler(f).load()
        log.info('Loaded %d bootstrap examples', len(bootstrap_examples))
        log.info('Training on bootstrap data...')
        nnet.train(bootstrap_examples)
        nnet.save_checkpoint(folder=args.checkpoint, filename='bootstrap.pth.tar')
        log.info('Bootstrap training complete, saved to %s/bootstrap.pth.tar',
                 args.checkpoint)

    log.info('Starting the learning process')
    coach.learn()


if __name__ == '__main__':
    main()
