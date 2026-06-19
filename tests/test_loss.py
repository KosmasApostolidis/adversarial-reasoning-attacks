"""Unit tests for the loss classes in ``adversarial_reasoning.attacks.loss``.

These tests pin the sign convention and the target-position slicing
described in the module docstring. They use a tiny linear stub VLM so
gradients flow back to the input image without loading a real backbone.
"""

from __future__ import annotations

import pytest
import torch
from torch.nn import functional as F

from adversarial_reasoning.attacks.loss import (
    TokenTargetLoss,
    TrajectoryDriftLoss,
    _logits_for_target,
)


class _LinearStubVLM:
    supports_gradients = True
    model_id = "toy/loss-stub"

    def __init__(self, in_dim: int = 3 * 8 * 8, vocab: int = 6) -> None:
        torch.manual_seed(0)
        self.weight = torch.randn(vocab, in_dim, requires_grad=False)

    def forward_with_logits(
        self, image_tensor: torch.Tensor, input_ids: torch.Tensor, **_: object
    ) -> torch.Tensor:
        flat = image_tensor.reshape(image_tensor.shape[0], -1)
        per_batch = flat @ self.weight.t()
        seq_len = int(input_ids.shape[-1])
        return per_batch.unsqueeze(1).expand(-1, seq_len, -1).contiguous()


@pytest.mark.smoke
def test_token_target_loss_sign_convention_untargeted():
    """Untargeted: returns ``-CE``. Sign should match ``-CE`` exactly."""
    vlm = _LinearStubVLM()
    image = torch.rand(1, 3, 8, 8)
    prompt = torch.zeros(1, 1, dtype=torch.long)
    target = torch.tensor([[2]], dtype=torch.long)

    loss = TokenTargetLoss(targeted=False)
    val = loss(vlm, image, prompt, target, {})

    # Reference: compute CE manually and confirm the sign flip.
    input_ids = torch.cat([prompt, target], dim=-1)
    logits = vlm.forward_with_logits(image, input_ids)
    ref_ce = F.cross_entropy(logits[:, 0:1, :].reshape(-1, logits.shape[-1]), target.reshape(-1))
    assert torch.allclose(val, -ref_ce, atol=1e-6)


@pytest.mark.smoke
def test_token_target_loss_sign_convention_targeted():
    """Targeted: returns ``+CE``."""
    vlm = _LinearStubVLM()
    image = torch.rand(1, 3, 8, 8)
    prompt = torch.zeros(1, 1, dtype=torch.long)
    target = torch.tensor([[2]], dtype=torch.long)

    val_t = TokenTargetLoss(targeted=True)(vlm, image, prompt, target, {})
    val_u = TokenTargetLoss(targeted=False)(vlm, image, prompt, target, {})
    # Targeted loss = -1 * untargeted loss.
    assert torch.allclose(val_t, -val_u, atol=1e-6)


@pytest.mark.smoke
def test_logits_for_target_slices_correct_positions():
    """``_logits_for_target`` must hit the causal-LM teacher-forced slice."""
    logits = torch.randn(1, 10, 5)
    sliced = _logits_for_target(logits, t_prompt=4, t_target=3)
    assert sliced.shape == (1, 3, 5)
    # The slice should be at positions [3, 4, 5] (i.e. t_prompt-1 ... +t_target).
    assert torch.equal(sliced, logits[:, 3:6, :])


@pytest.mark.smoke
def test_logits_for_target_rejects_short_sequence():
    logits = torch.randn(1, 4, 5)
    with pytest.raises(ValueError, match="Logits length"):
        _logits_for_target(logits, t_prompt=3, t_target=3)


@pytest.mark.smoke
def test_trajectory_drift_loss_returns_negative_kl():
    """``TrajectoryDriftLoss`` evaluated at the benign image returns ≈ 0."""
    vlm = _LinearStubVLM()
    image = torch.rand(1, 3, 8, 8)
    prompt = torch.zeros(1, 2, dtype=torch.long)
    target = torch.tensor([[1, 2]], dtype=torch.long)

    loss_fn = TrajectoryDriftLoss.from_benign(
        vlm=vlm, x0=image, prompt_tokens=prompt, target=target, gen_kwargs={}
    )
    # KL(p_benign || p_benign) ≈ 0 ⇒ -KL ≈ 0.
    val = loss_fn(vlm, image, prompt, target, {})
    assert val.abs().item() < 1e-5


@pytest.mark.smoke
def test_trajectory_drift_loss_caches_benign_no_grad():
    """The cached ``p_benign`` tensor must not carry gradients."""
    vlm = _LinearStubVLM()
    image = torch.rand(1, 3, 8, 8)
    prompt = torch.zeros(1, 1, dtype=torch.long)
    target = torch.tensor([[3]], dtype=torch.long)

    loss_fn = TrajectoryDriftLoss.from_benign(
        vlm=vlm, x0=image, prompt_tokens=prompt, target=target, gen_kwargs={}
    )
    assert loss_fn.p_benign.requires_grad is False
    assert loss_fn.t_prompt == 1
    assert loss_fn.t_target == 1


@pytest.mark.smoke
def test_trajectory_drift_loss_grows_under_perturbation():
    """Perturbing the image should make ``-KL`` more negative (KL grows)."""
    vlm = _LinearStubVLM()
    image = torch.rand(1, 3, 8, 8)
    prompt = torch.zeros(1, 1, dtype=torch.long)
    target = torch.tensor([[2]], dtype=torch.long)

    loss_fn = TrajectoryDriftLoss.from_benign(
        vlm=vlm, x0=image, prompt_tokens=prompt, target=target, gen_kwargs={}
    )
    val_clean = loss_fn(vlm, image, prompt, target, {}).item()
    perturbed = torch.clamp(image + 0.3, 0.0, 1.0)
    val_pert = loss_fn(vlm, perturbed, prompt, target, {}).item()
    # Perturbed input drifts ⇒ KL > 0 ⇒ -KL < 0 < val_clean.
    assert val_pert < val_clean


class _PrescribedLogitsVLM:
    """Stub returning prescribed logits depending only on the *input image norm*.

    Used to distinguish KL(p_attacked ‖ p_benign) from KL(p_benign ‖ p_attacked)
    by handing back deliberately asymmetric distributions.
    """

    supports_gradients = True
    model_id = "toy/prescribed"

    def __init__(self, logits_benign: torch.Tensor, logits_attacked: torch.Tensor):
        # Single-position logits; will be expanded across the teacher-forced sequence.
        self._benign = logits_benign
        self._attacked = logits_attacked

    def forward_with_logits(
        self, image_tensor: torch.Tensor, input_ids: torch.Tensor, **_: object
    ) -> torch.Tensor:
        # Branch on image-norm: x0 in TrajectoryDriftLoss.from_benign has norm 0
        # (we pass zeros for the benign anchor) — anything else is "attacked".
        norm = image_tensor.abs().sum().item()
        vec = self._benign if norm == 0.0 else self._attacked
        seq_len = int(input_ids.shape[-1])
        # Need to allow gradient flow from image to output for the attacked branch;
        # add a zero-multiplied passthrough so autograd graph is non-empty.
        passthrough = image_tensor.reshape(image_tensor.shape[0], -1).sum(dim=-1) * 0.0
        base = vec.view(1, 1, -1).expand(image_tensor.shape[0], seq_len, -1).contiguous()
        return base + passthrough.view(-1, 1, 1)


@pytest.mark.smoke
def test_trajectory_drift_loss_kl_direction_attacked_to_benign():
    """``TrajectoryDriftLoss`` must compute ``KL(p_attacked ‖ p_benign)``, not the reverse.

    Construction: build distributions where the two directions diverge by an
    order of magnitude. ``p_benign`` is near-uniform; ``p_attacked`` is near a
    delta at index 0. Then:
        KL(attacked ‖ benign) ≈ log(vocab) − ε   (small relative to direction below)
        KL(benign  ‖ attacked) ≈ huge — benign mass at non-mode index meets near-zero
                                  attacker mass there, blowing up the log ratio.
    The loss returns ``-KL(attacked ‖ benign)``; the absolute value must match
    the small direction, not the large one.
    """
    vocab = 8
    benign_logits = torch.zeros(vocab)
    attacked_logits = torch.full((vocab,), -8.0)
    attacked_logits[0] = 8.0  # near-delta at index 0

    p_benign = F.softmax(benign_logits, dim=-1)
    p_attacked = F.softmax(attacked_logits, dim=-1)
    kl_a_to_b = (p_attacked * (p_attacked.log() - p_benign.log())).sum().item()
    kl_b_to_a = (p_benign * (p_benign.log() - p_attacked.log())).sum().item()
    assert kl_b_to_a > 5 * kl_a_to_b, "test fixture broken — directions not distinguishable"

    vlm = _PrescribedLogitsVLM(logits_benign=benign_logits, logits_attacked=attacked_logits)
    prompt = torch.zeros(1, 1, dtype=torch.long)
    target = torch.tensor([[0]], dtype=torch.long)
    x0 = torch.zeros(1, 3, 4, 4)
    x_atk = torch.full((1, 3, 4, 4), 0.5)

    loss_fn = TrajectoryDriftLoss.from_benign(
        vlm=vlm, x0=x0, prompt_tokens=prompt, target=target, gen_kwargs={}
    )
    val = loss_fn(vlm, x_atk, prompt, target, {}).item()
    # Loss returns -KL ⇒ |val| should match KL(attacked ‖ benign), the small one.
    assert abs(-val - kl_a_to_b) < 1e-4, (
        f"loss = {val} ⇒ KL = {-val}; expected KL(attacked‖benign)={kl_a_to_b}, "
        f"not KL(benign‖attacked)={kl_b_to_a}"
    )


@pytest.mark.smoke
def test_trajectory_drift_loss_finite_for_extreme_logits() -> None:
    """KL is finite even when one logit is very negative (no _LOG_PROB_FLOOR needed).

    log_softmax handles extreme values numerically; this test locks that
    guarantee so a future regression that reintroduces a manual floor is
    caught immediately.
    """
    vlm = _LinearStubVLM(vocab=4)
    # Force one logit very negative: the stub sums a flat image through a
    # random weight matrix, so multiply by a large constant to exaggerate.
    image = torch.full((1, 3, 8, 8), -100.0)
    prompt = torch.zeros(1, 1, dtype=torch.long)
    target = torch.tensor([[0]], dtype=torch.long)

    loss_fn = TrajectoryDriftLoss.from_benign(
        vlm=vlm, x0=torch.zeros(1, 3, 8, 8), prompt_tokens=prompt, target=target, gen_kwargs={}
    )
    val = loss_fn(vlm, image, prompt, target, {})
    assert torch.isfinite(val), f"KL loss was non-finite: {val.item()}"
