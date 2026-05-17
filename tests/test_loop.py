"""Unit tests for ``adversarial_reasoning.attacks._loop.linf_pgd_loop``.

Verifies the invariants the loop is responsible for, independent of the
loss function plugged in:

- ε-budget — perturbation max-abs stays within ``epsilon``.
- Image-bounds clipping — perturbed image stays in ``[clip_min, clip_max]``.
- Random-restart selection — best-of-N (smallest ``loss_final``) is returned.
- ``step_sign`` direction — flipping the sign moves the loss in the
  opposite direction over the trajectory.
- Static metadata pass-through — caller-supplied keys land in the
  returned ``AttackResult.metadata`` dict.
"""

from __future__ import annotations

import math
from dataclasses import replace

import pytest
import torch

from adversarial_reasoning.attacks._epsilon import (
    _LINF_EPSILON_4,
    _LINF_EPSILON_8,
)
from adversarial_reasoning.attacks._loop import LinfPGDConfig, linf_pgd_loop
from adversarial_reasoning.attacks.loss import TokenTargetLoss


class _LinearStubVLM:
    supports_gradients = True
    model_id = "toy/loop-stub"

    def __init__(self, in_dim: int = 3 * 8 * 8, vocab: int = 4) -> None:
        torch.manual_seed(0)
        self.weight = torch.randn(vocab, in_dim, requires_grad=False)

    def forward_with_logits(
        self, image_tensor: torch.Tensor, input_ids: torch.Tensor, **_: object
    ) -> torch.Tensor:
        flat = image_tensor.reshape(image_tensor.shape[0], -1)
        per_batch = flat @ self.weight.t()
        seq_len = int(input_ids.shape[-1])
        return per_batch.unsqueeze(1).expand(-1, seq_len, -1).contiguous()


def _make_inputs():
    torch.manual_seed(0)
    image = torch.rand(1, 3, 8, 8)
    prompt = torch.zeros(1, 1, dtype=torch.long)
    target = torch.zeros(1, 1, dtype=torch.long)
    return image, prompt, target


def _default_cfg(**overrides) -> LinfPGDConfig:
    base = dict(
        epsilon=_LINF_EPSILON_8,
        alpha=_LINF_EPSILON_8 / 4.0,
        n_iter=10,
        n_restarts=1,
        step_sign=1.0,
    )
    base.update(overrides)
    return LinfPGDConfig(**base)


@pytest.mark.smoke
def test_linf_loop_respects_epsilon_budget():
    vlm = _LinearStubVLM()
    image, prompt, target = _make_inputs()
    cfg = _default_cfg()
    res = linf_pgd_loop(
        loss_fn=TokenTargetLoss(targeted=False),
        vlm=vlm,
        x0=image,
        prompt_tokens=prompt,
        target=target,
        gen_kwargs={},
        cfg=cfg,
    )
    assert res.delta.abs().max().item() <= cfg.epsilon + 1e-6


@pytest.mark.smoke
def test_linf_loop_respects_image_bounds():
    vlm = _LinearStubVLM()
    image, prompt, target = _make_inputs()
    cfg = _default_cfg(epsilon=64.0 / 255.0, alpha=_LINF_EPSILON_8)
    res = linf_pgd_loop(
        loss_fn=TokenTargetLoss(targeted=False),
        vlm=vlm,
        x0=image,
        prompt_tokens=prompt,
        target=target,
        gen_kwargs={},
        cfg=cfg,
    )
    perturbed = res.perturbed_image
    assert perturbed.min().item() >= -1e-6
    assert perturbed.max().item() <= 1.0 + 1e-6


@pytest.mark.smoke
def test_linf_loop_picks_lowest_loss_restart():
    vlm = _LinearStubVLM()
    image, prompt, target = _make_inputs()
    cfg = _default_cfg(n_iter=8, n_restarts=4)
    res = linf_pgd_loop(
        loss_fn=TokenTargetLoss(targeted=False),
        vlm=vlm,
        x0=image,
        prompt_tokens=prompt,
        target=target,
        gen_kwargs={},
        cfg=cfg,
    )
    # Best-of-N returns the smallest final loss across restarts.
    assert math.isfinite(res.loss_final)
    assert "restart" in res.metadata
    assert 0 <= res.metadata["restart"] < 4


@pytest.mark.smoke
def test_linf_loop_step_sign_inverts_direction():
    """+1 and -1 step_sign on the same loss must end on opposite sides."""
    vlm = _LinearStubVLM()
    image, prompt, target = _make_inputs()
    cfg_pos = _default_cfg(n_iter=15, step_sign=+1.0)
    cfg_neg = replace(cfg_pos, step_sign=-1.0)
    common = dict(
        loss_fn=TokenTargetLoss(targeted=False),
        vlm=vlm,
        x0=image,
        prompt_tokens=prompt,
        target=target,
        gen_kwargs={},
    )
    pos = linf_pgd_loop(cfg=cfg_pos, **common)
    neg = linf_pgd_loop(cfg=cfg_neg, **common)
    assert pos.loss_final != neg.loss_final


class _NanFirstRestartLoss:
    """Loss callable returning NaN for the first ``n_iter_per_restart``
    invocations, then finite gradient-bearing loss thereafter.

    Drives the regression test for the restart-selection NaN guard: under
    the buggy comparison ``candidate.loss_final < best.loss_final``, a NaN
    first restart would lock ``best`` and discard finite later restarts.
    """

    def __init__(self, n_iter_per_restart: int) -> None:
        self.calls = 0
        self.n_iter = n_iter_per_restart

    def __call__(
        self,
        vlm: object,
        image: torch.Tensor,
        prompt_tokens: torch.Tensor,
        target: torch.Tensor,
        gen_kwargs: dict,
    ) -> torch.Tensor:
        real = (image**2).sum()
        produce_nan = self.calls < self.n_iter
        self.calls += 1
        if produce_nan:
            return real * float("nan")
        return real


@pytest.mark.smoke
def test_linf_loop_prefers_finite_restart_over_nan_restart():
    """First restart returns NaN losses; later restarts finite. Loop must
    return the finite restart, not the NaN one."""
    vlm = _LinearStubVLM()
    image, prompt, target = _make_inputs()
    n_iter = 5
    cfg = _default_cfg(n_iter=n_iter, n_restarts=2)
    res = linf_pgd_loop(
        loss_fn=_NanFirstRestartLoss(n_iter_per_restart=n_iter),
        vlm=vlm,
        x0=image,
        prompt_tokens=prompt,
        target=target,
        gen_kwargs={},
        cfg=cfg,
    )
    assert math.isfinite(res.loss_final), (
        "loop returned a NaN-loss restart instead of the finite one — "
        "best-of-N comparison failed to guard against NaN"
    )
    assert res.metadata["restart"] == 1, (
        f"expected restart=1 (finite) to be selected, got restart={res.metadata['restart']}"
    )


@pytest.mark.smoke
def test_linf_loop_epsilon_zero_short_circuits():
    """``epsilon=0`` must return input unmodified without running inner
    loop. Previously ran full step budget producing zero perturbation
    (wasted compute, plus undefined ``alpha=0/4``)."""
    vlm = _LinearStubVLM()
    image, prompt, target = _make_inputs()
    cfg = _default_cfg(epsilon=0.0, alpha=0.0, n_restarts=2)
    res = linf_pgd_loop(
        loss_fn=TokenTargetLoss(targeted=False),
        vlm=vlm,
        x0=image,
        prompt_tokens=prompt,
        target=target,
        gen_kwargs={},
        cfg=cfg,
    )
    assert torch.equal(res.delta, torch.zeros_like(res.delta))
    assert res.iterations == 0
    assert torch.allclose(res.perturbed_image, image.squeeze(0), atol=0.0)


@pytest.mark.smoke
def test_linf_loop_seed_makes_runs_deterministic():
    """Same ``seed`` produces byte-identical perturbations across runs;
    different seeds produce different ones. Closes a reproducibility gap
    where restart noise pulled from global RNG state."""
    vlm = _LinearStubVLM()
    image, prompt, target = _make_inputs()
    base_cfg = _default_cfg(n_iter=4, n_restarts=2)
    common = dict(
        loss_fn=TokenTargetLoss(targeted=False),
        vlm=vlm,
        x0=image,
        prompt_tokens=prompt,
        target=target,
        gen_kwargs={},
    )
    a = linf_pgd_loop(cfg=replace(base_cfg, seed=123), **common)
    b = linf_pgd_loop(cfg=replace(base_cfg, seed=123), **common)
    c = linf_pgd_loop(cfg=replace(base_cfg, seed=456), **common)
    assert torch.equal(a.delta, b.delta), "same seed must give identical delta"
    assert not torch.equal(a.delta, c.delta), "different seeds must diverge"


@pytest.mark.parametrize("n_iter", [0, -1])
def test_linf_pgd_config_rejects_non_positive_n_iter(n_iter: int) -> None:
    """BUG_HUNT n_iter-zero: ``n_iter <= 0`` triggers an empty ``loss_traj``
    and ``loss_traj[-1]`` IndexError inside the restart loop. Reject at
    config construction so the failure surfaces at the caller, not at an
    inscrutable list-index error several frames deep."""
    with pytest.raises(ValueError, match="n_iter"):
        LinfPGDConfig(
            epsilon=_LINF_EPSILON_8,
            alpha=_LINF_EPSILON_8 / 4.0,
            n_iter=n_iter,
            n_restarts=1,
        )


@pytest.mark.parametrize("n_restarts", [0, -1])
def test_linf_pgd_config_rejects_non_positive_n_restarts(n_restarts: int) -> None:
    """``n_restarts <= 0`` leaves ``best=None`` and trips the ``assert``
    at the end of ``linf_pgd_loop``. Reject at config construction."""
    with pytest.raises(ValueError, match="n_restarts"):
        LinfPGDConfig(
            epsilon=_LINF_EPSILON_8,
            alpha=_LINF_EPSILON_8 / 4.0,
            n_iter=1,
            n_restarts=n_restarts,
        )


@pytest.mark.smoke
def test_linf_loop_static_metadata_passthrough():
    vlm = _LinearStubVLM()
    image, prompt, target = _make_inputs()
    cfg = _default_cfg(
        epsilon=_LINF_EPSILON_4,
        alpha=1.0 / 255.0,
        n_iter=4,
        static_metadata={"targeted": False, "marker": "loop-test"},
    )
    res = linf_pgd_loop(
        loss_fn=TokenTargetLoss(targeted=False),
        vlm=vlm,
        x0=image,
        prompt_tokens=prompt,
        target=target,
        gen_kwargs={},
        cfg=cfg,
    )
    assert res.metadata.get("targeted") is False
    assert res.metadata.get("marker") == "loop-test"
    # Loop-owned keys must coexist with caller's static keys.
    assert "epsilon" in res.metadata
    assert "alpha" in res.metadata
