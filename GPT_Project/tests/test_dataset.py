# tests/test_dataset.py
import numpy as np

from training.dataset import GPTDataset


def test_dataset_targets_are_shifted_inputs(tmp_path):
    data_path = tmp_path / "ids.npy"
    np.save(data_path, np.arange(100, dtype=np.uint16))

    dataset = GPTDataset(str(data_path), block_size=8)

    x, y = dataset[0]

    assert x.shape == (8,)
    assert y.shape == (8,)

    # Check shift
    assert (y[:-1] == x[1:]).all()
    assert (y == x + 1).all()