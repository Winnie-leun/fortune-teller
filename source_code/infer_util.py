"""给可视化和评估脚本共用的加载与生成。网页推理在 application/main.py，不引用这里。"""

from __future__ import annotations


def resolve_dtype(torch):
    if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    if torch.cuda.is_available():
        return torch.float16
    return torch.float32


def load_causal_lm(path, four_bit: bool = False):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    dtype = resolve_dtype(torch)
    kwargs = {"low_cpu_mem_usage": True}
    if torch.cuda.is_available():
        kwargs["device_map"] = "auto"
    if four_bit:
        if not torch.cuda.is_available():
            raise RuntimeError("4-bit 加载需要 CUDA GPU。")
        compute = dtype if dtype != torch.float32 else torch.float16
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=compute,
        )
    else:
        kwargs["torch_dtype"] = dtype

    tokenizer = AutoTokenizer.from_pretrained(path, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(path, **kwargs)
    model.config.use_cache = True
    model.eval()
    return model, tokenizer


def generate_reply(model, tokenizer, messages, max_new_tokens: int = 256) -> str:
    """采样参数和网页推理保持一致：temperature 0.7，top_p 0.9。"""
    import torch

    prompt = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    inputs = tokenizer(prompt, return_tensors="pt")
    device = next(model.parameters()).device
    inputs = {key: value.to(device) for key, value in inputs.items()}
    with torch.inference_mode():
        output_ids = model.generate(
            **inputs,
            do_sample=True,
            temperature=0.7,
            top_p=0.9,
            max_new_tokens=max_new_tokens,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
    new_tokens = output_ids[0, inputs["input_ids"].shape[-1] :]
    return tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
