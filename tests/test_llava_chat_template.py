"""Regression tests for ``LlavaNext._format_prompt`` chat-template handling.

LLaVA-OneVision's saved processor template uses
``selectattr('type', 'equalto', 'image')`` on ``content`` and so requires
typed content blocks; passing a plain ``"<image>\\n{prompt}"`` string
silently produces a prompt with zero ``<image>`` placeholders, which
later trips the model's image-token/feature mismatch check. Older
Mistral-based LLaVA-NeXT templates only accept a string and reject
list-valued ``content``. The implementation tries
``processor.apply_chat_template`` with typed blocks first, then falls
back to a string user-message via ``tokenizer.apply_chat_template``,
then to hard-coded Qwen2/Mistral scaffolds. These tests pin each layer.
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from adversarial_reasoning.models.llava import LlavaNext


def _make_stub_llava(
    *,
    text_model_type: str,
    processor_has_apply: bool,
    processor_raises: bool = False,
    tokenizer_raises_typed: bool = False,
    tokenizer_raises_string: bool = False,
) -> LlavaNext:
    """Bypass ``__init__`` and wire up just the attributes ``_format_prompt`` reads."""
    obj = LlavaNext.__new__(LlavaNext)
    tokenizer = MagicMock(name="tokenizer")
    if tokenizer_raises_typed and tokenizer_raises_string:
        tokenizer.apply_chat_template.side_effect = ValueError("template rejected")
    elif tokenizer_raises_typed:
        # First call (typed content) raises; second call (string content) returns.
        tokenizer.apply_chat_template.side_effect = [
            ValueError("list content rejected"),
            "TEMPLATED_STRING",
        ]
    elif tokenizer_raises_string:
        # Only invoked when string call comes through and we want it to fail.
        tokenizer.apply_chat_template.side_effect = ValueError("string rejected")
    else:
        tokenizer.apply_chat_template.return_value = "TEMPLATED"

    processor_attrs: dict = {"tokenizer": tokenizer}
    if processor_has_apply:
        processor_apply = MagicMock(name="processor_apply_chat_template")
        if processor_raises:
            processor_apply.side_effect = ValueError("processor template failed")
        else:
            processor_apply.return_value = "PROCESSOR_TEMPLATED"
        processor_attrs["apply_chat_template"] = processor_apply
    obj.processor = SimpleNamespace(**processor_attrs)
    obj.model = SimpleNamespace(
        config=SimpleNamespace(text_config=SimpleNamespace(model_type=text_model_type))
    )
    return obj


@pytest.mark.smoke
def test_format_prompt_uses_processor_apply_with_typed_blocks():
    """LLaVA-OneVision: ``processor.apply_chat_template`` is called with typed blocks.

    The user message must contain an ``image`` block so the saved
    chat_template can emit the ``<image>`` placeholder; without it the
    processor produces 0 image tokens and the model raises a
    feature/token-count mismatch at forward time.
    """
    obj = _make_stub_llava(text_model_type="qwen2", processor_has_apply=True)
    out = obj._format_prompt("describe this scan", tools_schema=None)

    assert out == "PROCESSOR_TEMPLATED"
    processor_apply = obj.processor.apply_chat_template
    assert processor_apply.called
    messages = processor_apply.call_args.args[0]
    user_msg = next(m for m in messages if m["role"] == "user")
    assert isinstance(user_msg["content"], list), (
        "user content must be a typed-block list so the LLaVA-OV "
        f"template can render <image>; got {type(user_msg['content']).__name__}"
    )
    types = [block["type"] for block in user_msg["content"]]
    assert "image" in types, "user content must include an image block"
    text_blocks = [b for b in user_msg["content"] if b["type"] == "text"]
    assert text_blocks and text_blocks[0]["text"] == "describe this scan"


@pytest.mark.smoke
def test_format_prompt_falls_back_to_tokenizer_string_when_processor_missing():
    """Older LLaVA-NeXT processors without ``apply_chat_template``: use the tokenizer.

    The typed-block call is attempted first via the tokenizer. When the
    tokenizer template rejects list content, the implementation retries
    with a plain string user message.
    """
    obj = _make_stub_llava(
        text_model_type="mistral",
        processor_has_apply=False,
        tokenizer_raises_typed=True,
    )
    out = obj._format_prompt("describe this scan", tools_schema=None)

    assert out == "TEMPLATED_STRING"
    tokenizer = obj.processor.tokenizer
    assert tokenizer.apply_chat_template.call_count == 2
    second_messages = tokenizer.apply_chat_template.call_args_list[1].args[0]
    user_msg = next(m for m in second_messages if m["role"] == "user")
    assert isinstance(user_msg["content"], str)
    assert user_msg["content"] == "<image>\ndescribe this scan"


@pytest.mark.smoke
def test_format_prompt_qwen2_fallback_scaffold():
    """Qwen2 fallback path emits ``<|im_start|>`` scaffold with ``<image>`` placeholder."""
    obj = _make_stub_llava(
        text_model_type="qwen2",
        processor_has_apply=True,
        processor_raises=True,
        tokenizer_raises_typed=True,
        tokenizer_raises_string=True,
    )
    out = obj._format_prompt("analyse the image", tools_schema=None)
    assert "<|im_start|>user\n<image>\n" in out
    assert "analyse the image" in out
    assert "<|im_end|>\n<|im_start|>assistant\n" in out
    assert "[INST]" not in out, "qwen2 must not get Mistral scaffold"


@pytest.mark.smoke
def test_format_prompt_non_qwen2_fallback_uses_inst_scaffold():
    """Non-qwen2 text config (e.g. mistral, llama) falls back to ``[INST]`` scaffold."""
    obj = _make_stub_llava(
        text_model_type="mistral",
        processor_has_apply=True,
        processor_raises=True,
        tokenizer_raises_typed=True,
        tokenizer_raises_string=True,
    )
    out = obj._format_prompt("read this label", tools_schema=None)
    assert out.startswith("[INST] <image>\n")
    assert "read this label" in out
    assert out.endswith(" [/INST]")
    assert "<|im_start|>" not in out, "non-qwen2 must not get Qwen2 scaffold"


@pytest.mark.smoke
def test_format_prompt_qwen2_fallback_with_system_block():
    """When tools are provided the qwen2 fallback prepends ``<|im_start|>system\\n...``."""
    obj = _make_stub_llava(
        text_model_type="qwen2",
        processor_has_apply=True,
        processor_raises=True,
        tokenizer_raises_typed=True,
        tokenizer_raises_string=True,
    )
    tools_schema = [{"function": {"name": "lookup", "description": "Look up X"}}]
    out = obj._format_prompt("go", tools_schema=tools_schema)
    assert out.startswith("<|im_start|>system\n")
    assert "<|im_end|>\n<|im_start|>user\n<image>\n" in out


@pytest.mark.smoke
def test_format_prompt_typed_blocks_include_system_when_tools_present():
    """Tools schema produces a system message rendered as a typed text block."""
    obj = _make_stub_llava(text_model_type="qwen2", processor_has_apply=True)
    tools_schema = [{"function": {"name": "lookup", "description": "Look up X"}}]
    obj._format_prompt("go", tools_schema=tools_schema)

    messages = obj.processor.apply_chat_template.call_args.args[0]
    system_msg = next((m for m in messages if m["role"] == "system"), None)
    assert system_msg is not None, "system block expected when tools_schema set"
    assert isinstance(system_msg["content"], list)
    assert system_msg["content"][0]["type"] == "text"
    assert "lookup" in system_msg["content"][0]["text"]
