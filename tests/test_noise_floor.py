"""Tests for the Phase-0 noise floor gate.

The guard check fires before any agent call, so no real agent or image
is required — the test only exercises the validation path.
"""

from __future__ import annotations

import pytest
from PIL import Image

from adversarial_reasoning.gates.noise_floor import run_noise_floor


def test_noise_floor_requires_at_least_two_seeds() -> None:
    # The ValueError guard fires before agent.run() is called,
    # so passing None as agent is sufficient.
    dummy_image = Image.new("RGB", (64, 64))
    with pytest.raises(ValueError, match="at least 2 seeds"):
        run_noise_floor(None, task_id="t", image=dummy_image, prompt="p", seeds=[42])  # type: ignore[arg-type]


def test_noise_floor_empty_seeds_raises() -> None:
    dummy_image = Image.new("RGB", (64, 64))
    with pytest.raises(ValueError, match="at least 2 seeds"):
        run_noise_floor(None, task_id="t", image=dummy_image, prompt="p", seeds=[])  # type: ignore[arg-type]
