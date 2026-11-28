"""Apply PASTA equation (2) through a Hugging Face eager attention mask."""

from contextlib import ExitStack, contextmanager
from functools import partial
import math

import torch


def token_positions(offsets, spans):
    """Map occurrence-specific character spans in the rendered prompt to key positions."""
    positions = set()
    for start, end in spans:
        matches = {i for i, (a, b) in enumerate(offsets) if a < b and a < end and b > start}
        if not matches:
            raise ValueError(f"No tokens overlap prompt span {start}:{end}")
        positions.update(matches)
    return sorted(positions)


def bias_attention(module, args, kwargs, *, heads, positions, log_boost):
    mask = kwargs.get("attention_mask")
    if mask is None or mask.ndim != 4 or mask.dtype == torch.bool:
        raise RuntimeError("PASTA requires a 4-D additive causal mask from eager attention.")
    if positions[-1] >= mask.shape[-1]:
        raise RuntimeError("PASTA key position is outside the attention mask.")
    # Adding -log(alpha) to selected key logits is equivalent to scaling
    # every other attention probability by alpha and then renormalizing.
    bias = mask.new_zeros((1, module.config.num_attention_heads, 1, mask.shape[-1]))
    head_index = torch.tensor(heads, device=mask.device)
    key_index = torch.tensor(positions, device=mask.device)
    bias[0, head_index[:, None], 0, key_index] = log_boost
    return args, {**kwargs, "attention_mask": mask + bias}


@contextmanager
def steer(model, head_map, positions, alpha):
    with ExitStack() as stack:
        if positions:
            for layer, heads in head_map.items():
                attention = model.model.layers[layer].self_attn
                hook = attention.register_forward_pre_hook(
                    partial(bias_attention, heads=heads, positions=positions, log_boost=-math.log(alpha)),
                    with_kwargs=True,
                )
                stack.callback(hook.remove)
        yield


class LocalModel:
    def __init__(self, model_id, revision, device, dtype):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable. Install a CUDA-enabled PyTorch build.")
        self.tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision, use_fast=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_id, revision=revision, attn_implementation="eager",
            dtype=getattr(torch, dtype), device_map={"": device},
        ).eval()
        if self.model.config.model_type not in {"llama", "qwen3"}:
            raise ValueError("This attention integration supports Llama and Qwen3 text models.")
        if not self.tokenizer.is_fast:
            raise ValueError("PASTA requires a fast tokenizer for character offsets.")
        # The Qwen3 Base generation config stops at end-of-text, while its
        # chat template terminates each turn with <|im_end|>.
        if self.model.config.model_type == "qwen3" and "<|im_end|>" in self.tokenizer.all_special_tokens:
            turn_end = self.tokenizer.convert_tokens_to_ids("<|im_end|>")
            eos_ids = self.model.generation_config.eos_token_id
            if not isinstance(eos_ids, list):
                eos_ids = [] if eos_ids is None else [eos_ids]
            self.model.generation_config.eos_token_id = list(dict.fromkeys([*eos_ids, turn_end]))
        self.device = device

    def __call__(self, messages, max_tokens, *, skill_text=None, spans=(), heads=None,
                 alpha=0.01, temperature=0.0, seed=None):
        rendered = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False,
        )
        inputs = self.tokenizer(rendered, add_special_tokens=False, return_tensors="pt",
                                return_offsets_mapping=bool(spans))
        positions = []
        if spans:
            if not heads or skill_text is None:
                raise ValueError("PASTA spans require original skill text and an attention-head map.")
            # SR-Agents prepends the exact skill immediately after this label.
            prefix = "Relevant Skill:\n" + skill_text + "\n\n"
            start = rendered.index(prefix) + len("Relevant Skill:\n")
            spans_in_prompt = [(start + a, start + b) for a, b in spans]
            positions = token_positions(inputs.pop("offset_mapping")[0].tolist(), spans_in_prompt)
        prompt_length = inputs["input_ids"].shape[-1]
        context_limit = self.model.config.max_position_embeddings
        if prompt_length + max_tokens > context_limit:
            raise ValueError(f"Requested {prompt_length + max_tokens} tokens with context limit {context_limit}.")
        inputs = inputs.to(self.device)
        options = {"do_sample": temperature > 0, "max_new_tokens": max_tokens, "use_cache": True}
        if temperature > 0:
            options["temperature"] = temperature
        else:
            options.update(temperature=None, top_p=None, top_k=None)
        if seed is not None:
            torch.manual_seed(seed)
        with torch.inference_mode(), steer(self.model, heads, positions, alpha):
            output = self.model.generate(**inputs, **options)
        tokens = output[0, prompt_length:]
        return self.tokenizer.decode(tokens, skip_special_tokens=True), len(positions), len(tokens)
