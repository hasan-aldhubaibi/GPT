# tests/test_sampler.py
import torch

from inference.sampler import apply_repetition_penalty, sample


def test_repetition_penalty_lowers_seen_tokens():
    logits = torch.tensor([[2.0, -2.0, 1.0]])

    out = apply_repetition_penalty(
        logits.clone(),
        generated_tokens=[0, 1],
        penalty=2.0
    )

    assert out[0, 0] < logits[0, 0]
    assert out[0, 1] < logits[0, 1]
    assert out[0, 2] == logits[0, 2]


def test_sample_with_top_k_larger_than_vocab():
    logits = torch.randn(1, 10)

    next_token = sample(logits, generated_tokens=[1, 2], top_k=40)

    assert next_token.shape == (1, 1)
    assert 0 <= next_token.item() < 10