import pytest
import numpy as np

escnn = pytest.importorskip("escnn", reason="escnn not installed")

import torch
from utils import dotdict
from hive.HiveLogic import NUM_CHANNELS, BOARD_SIZE, ACTION_SIZE


@pytest.fixture
def small_args():
    return dotdict({
        'num_channels': 64,
        'num_res_blocks': 2,
    })


class FakeGame:
    def getBoardSize(self):
        return (NUM_CHANNELS, BOARD_SIZE)

    def getActionSize(self):
        return ACTION_SIZE


@pytest.fixture
def game():
    return FakeGame()


@pytest.fixture
def model(game, small_args):
    from hive.pytorch.HiveNNet import HiveNNet
    return HiveNNet(game, small_args)


def test_output_shapes(model):
    batch_size = 2
    x = torch.randn(batch_size, NUM_CHANNELS, BOARD_SIZE, BOARD_SIZE)
    pi, v = model(x)
    assert pi.shape == (batch_size, ACTION_SIZE)
    assert v.shape == (batch_size, 1)


def test_value_range(model):
    x = torch.randn(1, NUM_CHANNELS, BOARD_SIZE, BOARD_SIZE)
    _, v = model(x)
    assert v.item() >= -1.0
    assert v.item() <= 1.0


def test_policy_log_probabilities(model):
    x = torch.randn(1, NUM_CHANNELS, BOARD_SIZE, BOARD_SIZE)
    pi, _ = model(x)
    # log_softmax output: all values <= 0, exp sums to 1
    assert (pi <= 0).all()
    probs = torch.exp(pi)
    assert abs(probs.sum().item() - 1.0) < 1e-5


def test_single_sample(model):
    x = torch.randn(1, NUM_CHANNELS, BOARD_SIZE, BOARD_SIZE)
    pi, v = model(x)
    assert pi.shape == (1, ACTION_SIZE)
    assert v.shape == (1, 1)


def test_backward_pass(model):
    x = torch.randn(1, NUM_CHANNELS, BOARD_SIZE, BOARD_SIZE)
    pi, v = model(x)
    loss = -pi.sum() + v.sum()
    loss.backward()
    # Check that gradients exist on at least one parameter
    has_grad = any(p.grad is not None for p in model.parameters())
    assert has_grad
