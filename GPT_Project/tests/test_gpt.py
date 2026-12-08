# tests/test_gpt.py
import torch
from model.gpt import GPT

config = {
    "vocab_size": 100,
    "block_size": 16,
    "n_layer": 2,
    "n_head": 4,
    "d_model": 32,
    "dropout": 0.1
}


def test_gpt_logits_shape():
    model = GPT(config)

    x = torch.randint(0, 100, (2, 8))
    out = model(x)

    assert out.shape == (2, 8, config["vocab_size"])


def test_gpt_weight_tying():
    model = GPT(config)

    assert model.head.weight is model.token_emb.weight