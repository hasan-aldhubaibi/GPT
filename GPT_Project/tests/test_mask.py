# tests/test_mask.py
import torch
from model.attention import MultiHeadAttention


def test_causal_mask():
    torch.manual_seed(0)

    x = torch.randn(1, 4, 8)

    attn = MultiHeadAttention(
        d_model=8,
        n_head=2,
        dropout=0.0,
        block_size=4
    )

    with torch.no_grad():
        out, weights = attn(x, return_attn=True)

    assert weights.shape == (1, 2, 4, 4)

    # No attention to future tokens
    upper = torch.triu(torch.ones(4, 4, dtype=torch.bool), diagonal=1)
    assert (weights[0][:, upper] == 0).all()

    # Each row is a probability distribution
    assert torch.allclose(weights.sum(-1), torch.ones(1, 2, 4))