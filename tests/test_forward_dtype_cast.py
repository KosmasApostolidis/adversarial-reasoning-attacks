"""Regression tests for ``forward_with_logits`` dtype casting (BUG_HUNT B-03).

Attacks build adversarial leaves in fp32 but VLMs may run fp16/bf16.
Recent transformers tightened dtype checks; the wrappers must cast
``pixel_values`` to the model's dtype before forwarding.
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

import torch

from adversarial_reasoning.models.llava import LlavaNext
from adversarial_reasoning.models.qwen_vl import QwenVL


def _stub_model_capturing_pv_dtype(model_dtype: torch.dtype):
    """Build a stub model that records the dtype of pixel_values it receives."""
    captured: dict[str, torch.dtype] = {}

    def _fake_forward(*, pixel_values, input_ids, **_):
        captured["pixel_values_dtype"] = pixel_values.dtype
        return SimpleNamespace(logits=torch.zeros(1, input_ids.shape[1], 4))

    model = MagicMock(name="vlm-model")
    model.training = False
    model.dtype = model_dtype
    model.side_effect = _fake_forward
    return model, captured


def test_qwen_vl_forward_casts_pixel_values_to_model_dtype():
    obj = QwenVL.__new__(QwenVL)
    obj.model, captured = _stub_model_capturing_pv_dtype(torch.float16)
    image = torch.rand(1, 3, 16, 16, dtype=torch.float32)  # adversarial leaf is fp32
    input_ids = torch.zeros(1, 4, dtype=torch.long)
    obj.forward_with_logits(image, input_ids)
    assert captured["pixel_values_dtype"] == torch.float16


def test_qwen_vl_forward_skips_cast_when_dtype_matches():
    obj = QwenVL.__new__(QwenVL)
    obj.model, captured = _stub_model_capturing_pv_dtype(torch.float32)
    image = torch.rand(1, 3, 16, 16, dtype=torch.float32)
    input_ids = torch.zeros(1, 4, dtype=torch.long)
    obj.forward_with_logits(image, input_ids)
    assert captured["pixel_values_dtype"] == torch.float32


def test_llava_forward_casts_pixel_values_to_model_dtype():
    obj = LlavaNext.__new__(LlavaNext)
    obj.model, captured = _stub_model_capturing_pv_dtype(torch.bfloat16)
    image = torch.rand(1, 3, 16, 16, dtype=torch.float32)
    input_ids = torch.zeros(1, 4, dtype=torch.long)
    obj.forward_with_logits(image, input_ids)
    assert captured["pixel_values_dtype"] == torch.bfloat16


def test_llava_forward_tolerates_model_without_dtype_attr():
    """If ``model.dtype`` is missing, fall back to first parameter's dtype."""
    obj = LlavaNext.__new__(LlavaNext)

    captured: dict[str, torch.dtype] = {}

    def _fake_forward(*, pixel_values, input_ids, **_):
        captured["pixel_values_dtype"] = pixel_values.dtype
        return SimpleNamespace(logits=torch.zeros(1, input_ids.shape[1], 4))

    model = MagicMock(name="vlm-no-dtype")
    model.training = False
    model.dtype = None  # MagicMock auto-creates attrs on getattr, so del doesn't work
    model.side_effect = _fake_forward
    # Give the model real parameters so the fallback to next(parameters()).dtype
    # returns a real dtype instead of a MagicMock.
    model.parameters.return_value = iter([torch.nn.Parameter(torch.empty(1, dtype=torch.float16))])
    obj.model = model

    image = torch.rand(1, 3, 16, 16, dtype=torch.float32)
    input_ids = torch.zeros(1, 4, dtype=torch.long)
    obj.forward_with_logits(image, input_ids)
    assert captured["pixel_values_dtype"] == torch.float16
