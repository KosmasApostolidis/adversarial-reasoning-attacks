"""Regression tests for ``LlavaNext._format_prompt`` chat-template handling.

LLaVA-OneVision uses a Qwen2 text backbone whose tokenizer rejects
list-valued ``content``. Earlier code passed
``[{"type":"image"}, {"type":"text","text":prompt}]`` and crashed for
that family. The fix passes user content as a plain string
``f"<image>\n{prompt}"`` and, when ``apply_chat_template`` raises,
falls back to a Qwen2 ``<|im_start|>`` scaffold for qwen2 text
configs and to the legacy ``[INST]`` scaffold otherwise.

These tests pin all three behaviours by stubbing the processor +
``model.config`` so no HF weights are loaded.
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from adversarial_reasoning.models.llava import LlavaNext


def _make_stub_llava(*, text_model_type: str, raise_on_template: bool) -> LlavaNext:
    """Bypass ``__init__`` and wire up just the attributes ``_format_prompt`` reads."""
    obj = LlavaNext.__new__(LlavaNext)
    tokenizer = MagicMock(name="tokenizer")
    if raise_on_template:
        tokenizer.apply_chat_template.side_effect = ValueError("list content rejected")
    else:
        tokenizer.apply_chat_template.return_value = "TEMPLATED"
    obj.processor = SimpleNamespace(tokenizer=tokenizer)
    obj.model = SimpleNamespace(
        config=SimpleNamespace(text_config=SimpleNamespace(model_type=text_model_type))
    )
    return obj


@pytest.mark.smoke
def test_format_prompt_uses_string_user_content_not_list():
    """``apply_chat_template`` must be called with ``content`` as a *string*.

    The Qwen2/LLaMA Jinja templates reject list-valued ``content`` — pin the
    user message to a plain ``<image>\\n{prompt}`` string.
    """
    obj = _make_stub_llava(text_model_type="qwen2", raise_on_template=False)
    obj._format_prompt("describe this scan", tools_schema=None)

    tokenizer = obj.processor.tokenizer
    assert tokenizer.apply_chat_template.called
    messages = tokenizer.apply_chat_template.call_args.args[0]
    user_msg = next(m for m in messages if m["role"] == "user")
    assert isinstance(user_msg["content"], str), (
        f"user content must be str (Qwen2 template rejects lists); got "
        f"{type(user_msg['content']).__name__}"
    )
    assert user_msg["content"] == "<image>\ndescribe this scan"


@pytest.mark.smoke
def test_format_prompt_qwen2_fallback_scaffold():
    """Qwen2 fallback path emits ``<|im_start|>`` scaffold with ``<image>`` placeholder."""
    obj = _make_stub_llava(text_model_type="qwen2", raise_on_template=True)
    out = obj._format_prompt("analyse the image", tools_schema=None)
    assert "<|im_start|>user\n<image>\n" in out
    assert "analyse the image" in out
    assert "<|im_end|>\n<|im_start|>assistant\n" in out
    assert "[INST]" not in out, "qwen2 must not get Mistral scaffold"


@pytest.mark.smoke
def test_format_prompt_non_qwen2_fallback_uses_inst_scaffold():
    """Non-qwen2 text config (e.g. mistral, llama) falls back to ``[INST]`` scaffold."""
    obj = _make_stub_llava(text_model_type="mistral", raise_on_template=True)
    out = obj._format_prompt("read this label", tools_schema=None)
    assert out.startswith("[INST] <image>\n")
    assert "read this label" in out
    assert out.endswith(" [/INST]")
    assert "<|im_start|>" not in out, "non-qwen2 must not get Qwen2 scaffold"


@pytest.mark.smoke
def test_format_prompt_qwen2_fallback_with_system_block():
    """When tools are provided the qwen2 fallback prepends ``<|im_start|>system\\n...``."""
    obj = _make_stub_llava(text_model_type="qwen2", raise_on_template=True)
    tools_schema = [{"function": {"name": "lookup", "description": "Look up X"}}]
    out = obj._format_prompt("go", tools_schema=tools_schema)
    assert out.startswith("<|im_start|>system\n")
    assert "<|im_end|>\n<|im_start|>user\n<image>\n" in out
