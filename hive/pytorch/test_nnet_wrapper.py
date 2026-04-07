import pytest
import os
import tempfile
import numpy as np

escnn = pytest.importorskip("escnn", reason="escnn not installed")

from hive.HiveLogic import NUM_CHANNELS, BOARD_SIZE, ACTION_SIZE


class FakeGame:
    """Lightweight stand-in so tests don't need nokamute."""
    def getBoardSize(self):
        return (NUM_CHANNELS, BOARD_SIZE)

    def getActionSize(self):
        return ACTION_SIZE


@pytest.fixture
def game():
    return FakeGame()


@pytest.fixture
def wrapper(game, monkeypatch):
    import hive.pytorch.NNet as nnet_module
    # Use small model for speed
    monkeypatch.setattr(nnet_module, 'args', nnet_module.dotdict({
        'lr': 0.001,
        'dropout': 0.3,
        'epochs': 1,
        'batch_size': 4,
        'cuda': False,
        'num_channels': 64,
        'num_res_blocks': 2,
    }))
    from hive.pytorch.NNet import NNetWrapper
    return NNetWrapper(game)


def test_predict_shapes(wrapper):
    board = np.zeros((NUM_CHANNELS, BOARD_SIZE, BOARD_SIZE), dtype=np.float32)
    pi, v = wrapper.predict(board)
    assert pi.shape == (ACTION_SIZE,)
    assert v.shape == (1,)


def test_policy_sums_to_one(wrapper):
    board = np.random.randn(NUM_CHANNELS, BOARD_SIZE, BOARD_SIZE).astype(np.float32)
    pi, _ = wrapper.predict(board)
    assert abs(pi.sum() - 1.0) < 1e-4


def test_train_runs(wrapper):
    board = np.random.randn(NUM_CHANNELS, BOARD_SIZE, BOARD_SIZE).astype(np.float32)
    pi = np.random.dirichlet(np.ones(ACTION_SIZE)).astype(np.float32)
    v = 1.0
    examples = [(board, pi, v)] * 8
    # Should run without error
    wrapper.train(examples)


def test_save_load_checkpoint(wrapper):
    board = np.random.randn(NUM_CHANNELS, BOARD_SIZE, BOARD_SIZE).astype(np.float32)
    pi_before, v_before = wrapper.predict(board)

    with tempfile.TemporaryDirectory() as tmpdir:
        wrapper.save_checkpoint(folder=tmpdir, filename='test.pth.tar')
        assert os.path.exists(os.path.join(tmpdir, 'test.pth.tar'))

        wrapper.load_checkpoint(folder=tmpdir, filename='test.pth.tar')
        pi_after, v_after = wrapper.predict(board)

    np.testing.assert_array_almost_equal(pi_before, pi_after, decimal=5)
    np.testing.assert_array_almost_equal(v_before, v_after, decimal=5)


def test_load_nonexistent_raises(wrapper):
    with pytest.raises(FileNotFoundError):
        wrapper.load_checkpoint(folder='/nonexistent', filename='nope.pth.tar')
