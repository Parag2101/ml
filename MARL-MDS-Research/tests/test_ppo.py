import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))

from reinforcement_learning.ppo import sequence_ppo_loss


def _loss(new_log_probabilities, reference_log_probabilities, token_mask):
    return sequence_ppo_loss(
        new_token_log_probabilities=new_log_probabilities,
        old_token_log_probabilities=new_log_probabilities.detach(),
        advantages=torch.zeros(new_log_probabilities.shape[0]),
        token_mask=token_mask,
        values=torch.zeros(new_log_probabilities.shape[0]),
        returns=torch.zeros(new_log_probabilities.shape[0]),
        entropy=torch.zeros_like(new_log_probabilities),
        value_coefficient=0.0,
        entropy_coefficient=0.0,
        reference_token_log_probabilities=reference_log_probabilities,
        kl_coefficient=1.0,
    )


def test_sequence_ppo_penalizes_policy_log_probability_above_reference():
    new_log_probabilities = torch.tensor([[-0.5, -0.4]], requires_grad=True)
    reference_log_probabilities = torch.tensor([[-0.8, -0.7]])
    token_mask = torch.ones_like(new_log_probabilities)

    losses = _loss(new_log_probabilities, reference_log_probabilities, token_mask)
    losses["loss"].backward()

    torch.testing.assert_close(losses["kl"], torch.tensor(0.3), atol=1e-6, rtol=0)
    assert torch.all(new_log_probabilities.grad > 0)


def test_sequence_ppo_reference_penalty_ignores_padding_tokens():
    new_log_probabilities = torch.tensor([[-0.5, -0.4, -0.1]])
    reference_log_probabilities = torch.tensor([[-0.8, -0.7, -9.0]])
    token_mask = torch.tensor([[1.0, 1.0, 0.0]])

    losses = _loss(new_log_probabilities, reference_log_probabilities, token_mask)

    torch.testing.assert_close(losses["kl"], torch.tensor(0.3), atol=1e-6, rtol=0)
