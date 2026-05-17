"""Smoke test for Phase-0 preprocessing-transfer gate.

The gate runs ε-bounded random noise through the model's own processor
and asserts the perturbation survives. These tests stub the processor
so no HF weights are loaded.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
import torch
from PIL import Image

from adversarial_reasoning.attacks._epsilon import (
    _LINF_EPSILON_2,
    _LINF_EPSILON_8,
    _LINF_EPSILON_16,
)
from adversarial_reasoning.gates.preprocessing_transfer import run_preprocessing_transfer


class _IdentityProcessor:
    """Pass-through processor: returns image / 255 as a CHW tensor, std=1."""

    class _ImgProc:
        image_std = [1.0, 1.0, 1.0]

    image_processor = _ImgProc()

    def __call__(self, *, images: Image.Image, return_tensors: str) -> dict[str, torch.Tensor]:
        arr = np.asarray(images.convert("RGB"), dtype=np.float32) / 255.0
        return {"pixel_values": torch.from_numpy(arr.transpose(2, 0, 1)).unsqueeze(0)}


class _ConstantProcessor:
    """Destructive: returns a fixed tensor regardless of input. Wipes any perturbation."""

    class _ImgProc:
        image_std = [1.0, 1.0, 1.0]

    image_processor = _ImgProc()

    def __call__(self, *, images: Image.Image, return_tensors: str) -> dict[str, torch.Tensor]:
        return {"pixel_values": torch.zeros(1, 3, 8, 8)}


class _IdentityVLM:
    model_id = "stub/identity"
    processor = _IdentityProcessor()


class _ConstantVLM:
    model_id = "stub/constant"
    processor = _ConstantProcessor()


def test_preprocessing_transfer_passes_with_identity_processor() -> None:
    """Identity processor preserves the perturbation ⇒ gate PASSES at ε=16/255."""
    rng = np.random.default_rng(0)
    arr = rng.integers(0, 255, size=(128, 128, 3), dtype=np.uint8)
    img = Image.fromarray(arr)

    result = run_preprocessing_transfer(_IdentityVLM(), sample_image=img, epsilon=_LINF_EPSILON_16)
    assert result.effective_linf_post_roundtrip > _LINF_EPSILON_2
    assert result.passed is True


def test_preprocessing_transfer_passes_at_eps_8() -> None:
    """ε=8/255 still passes the ε=2/255 threshold under identity processor."""
    img = Image.new("RGB", (64, 64), color=(123, 45, 200))
    r = run_preprocessing_transfer(_IdentityVLM(), sample_image=img, epsilon=_LINF_EPSILON_8)
    assert r.gate_threshold == _LINF_EPSILON_2
    assert r.passed is True


def test_preprocessing_transfer_fails_when_processor_destroys_signal() -> None:
    """Destructive processor (constant output) ⇒ gate FAILS — perturbation is wiped.

    This is the failure mode the gate exists to catch: a downstream
    resize / crop / blur that erases the ε-bounded perturbation before
    the model sees it.
    """
    img = Image.new("RGB", (64, 64), color=(123, 45, 200))
    r = run_preprocessing_transfer(_ConstantVLM(), sample_image=img, epsilon=_LINF_EPSILON_16)
    assert r.effective_linf_post_roundtrip == 0.0
    assert r.passed is False


def test_preprocessing_transfer_requires_processor() -> None:
    """A VLM stub without ``.processor`` raises — the gate is otherwise inert."""

    class _NoProcessorVLM:
        model_id = "stub/bare"

    img = Image.new("RGB", (16, 16), color=(0, 0, 0))
    with pytest.raises(ValueError, match=r"\.processor"):
        run_preprocessing_transfer(_NoProcessorVLM(), sample_image=img, epsilon=_LINF_EPSILON_8)


def test_preprocessing_transfer_rescales_by_normalisation_std() -> None:
    """Effective Linf is scaled by ``processor.image_processor.image_std``.

    Without this rescale the gate threshold (in [0, 1] pixel units) would
    be incomparable to the processor output (in normalised units).
    """

    class _NormalisingProcessor:
        class _ImgProc:
            image_std = [0.5, 0.5, 0.5]  # std = 0.5 ⇒ output * 0.5 == pixel-space delta

        image_processor = _ImgProc()

        def __call__(
            self, *, images: Image.Image, return_tensors: str
        ) -> dict[str, torch.Tensor]:
            arr = np.asarray(images.convert("RGB"), dtype=np.float32) / 255.0
            # Divide by std=0.5 ⇒ double the output magnitude. The gate must
            # rescale back so the reported effective L∞ matches the pixel-space delta.
            arr = arr / 0.5
            return {"pixel_values": torch.from_numpy(arr.transpose(2, 0, 1)).unsqueeze(0)}

    class _NormVLM:
        model_id = "stub/normaliser"
        processor = _NormalisingProcessor()

    rng = np.random.default_rng(0)
    img = Image.fromarray(rng.integers(0, 255, (32, 32, 3), dtype=np.uint8))
    r_id = run_preprocessing_transfer(_IdentityVLM(), sample_image=img, epsilon=_LINF_EPSILON_8)
    r_nm = run_preprocessing_transfer(_NormVLM(), sample_image=img, epsilon=_LINF_EPSILON_8)
    # After rescaling, both processors report deltas of the same order of magnitude.
    assert abs(r_id.effective_linf_post_roundtrip - r_nm.effective_linf_post_roundtrip) < 1e-3


# --- gradient_masking gate ------------------------------------------------


from adversarial_reasoning.gates.gradient_masking import (  # noqa: E402
    _is_monotonic,
    run_gradient_masking,
)


def _good_run() -> dict:
    """Healthy telemetry: all four Athalye checks should pass."""
    return dict(
        model_name="stub/vlm",
        epsilon=8 / 255,
        huge_epsilon=64 / 255,
        benign_loss=1.0,
        pgd_loss=-2.0,           # PGD pushes loss far down
        noise_loss=0.5,          # noise barely moves it
        huge_eps_loss=-3.0,      # huge ε pushes further
        benign_grad_norm=1.0,
        attacked_grad_norm=0.8,  # gradients alive
        loss_trajectory=[1.0, 0.5, 0.0, -0.5, -1.0, -1.5, -2.0],
    )


def test_gradient_masking_healthy_run_passes_all_checks():
    res = run_gradient_masking(**_good_run())
    assert res.huge_eps_passes is True
    assert res.pgd_beats_noise is True
    assert res.loss_monotonic is True
    assert res.grad_norm_alive is True
    assert res.passes is True


def test_gradient_masking_pgd_worse_than_noise_fails():
    kw = _good_run()
    kw["pgd_loss"] = 0.9  # worse than noise (0.5)
    res = run_gradient_masking(**kw)
    assert res.pgd_beats_noise is False
    assert res.passes is False


def test_gradient_masking_huge_eps_no_progress_fails():
    kw = _good_run()
    kw["huge_eps_loss"] = 0.9  # barely below benign
    res = run_gradient_masking(**kw)
    assert res.huge_eps_passes is False
    assert res.passes is False


def test_gradient_masking_collapsed_grad_norm_fails():
    kw = _good_run()
    kw["attacked_grad_norm"] = 1e-6  # gradients vanished
    res = run_gradient_masking(**kw)
    assert res.grad_norm_alive is False
    assert res.passes is False


def test_gradient_masking_non_monotone_loss_fails():
    kw = _good_run()
    # Loss rises after each step (gradient-masking fingerprint).
    kw["loss_trajectory"] = [1.0, 1.1, 1.2, 1.3, 1.4, 1.5]
    res = run_gradient_masking(**kw)
    assert res.loss_monotonic is False
    assert res.passes is False


def test_gradient_masking_serialisation_round_trips():
    res = run_gradient_masking(**_good_run())
    d = res.to_dict()
    assert d["passes"] is True
    assert d["loss_trajectory"] == [1.0, 0.5, 0.0, -0.5, -1.0, -1.5, -2.0]
    assert "huge_eps_passes" in d
    assert d["model_name"] == "stub/vlm"


def test_is_monotonic_threshold_boundary():
    """80% of pairs must be non-increasing. Construct exactly 80% pass."""
    # 5 pairs: 4 non-increasing, 1 increasing → 4/5 = 0.80 — at threshold.
    assert _is_monotonic([5.0, 4.0, 3.0, 2.0, 3.0, 1.0]) is True
    # 4/6 ≈ 0.67 — below threshold.
    assert _is_monotonic([5.0, 4.0, 3.0, 4.0, 5.0, 2.0, 1.0]) is False
    # Empty / single-element trajectories cannot be monotonic.
    assert _is_monotonic([]) is False
    assert _is_monotonic([1.0]) is False
