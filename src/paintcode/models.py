"""Load a policy model the same way for training and for generating."""
from __future__ import annotations

from typing import Any


def load_policy(name: str, load_4bit: bool = False, cpu: bool = False) -> Any:
    import torch
    import transformers

    # Large Qwen models are multimodal classes. An adapter trained on one class does not fit another.
    arch = transformers.AutoConfig.from_pretrained(name).architectures[0]
    kwargs: dict[str, Any] = {"dtype": torch.float32}
    if not cpu:
        bf16 = torch.cuda.is_bf16_supported(including_emulation=False)
        kwargs = {"dtype": torch.bfloat16 if bf16 else torch.float16, "device_map": "auto"}
        if load_4bit:
            kwargs["quantization_config"] = transformers.BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=kwargs["dtype"])
    return getattr(transformers, arch).from_pretrained(name, **kwargs)


def chat_text(tok: Any, messages: list[dict[str, str]]) -> str:
    """Thinking is off: otherwise the reply budget is used up before any SVG appears."""
    return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
