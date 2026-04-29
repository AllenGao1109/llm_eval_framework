"""
Model Providers
===============
Unified interface for loading and running HuggingFace models.
Tracks latency, memory, and throughput automatically.
"""

import time
import gc
from dataclasses import dataclass, field
from typing import Optional

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


@dataclass
class GenerationResult:
    """Single generation output with metadata."""
    text: str
    input_tokens: int
    output_tokens: int
    latency_s: float            # Total wall-clock time
    time_to_first_token_s: float  # TTFT (approximated for non-streaming)
    tokens_per_second: float
    peak_memory_mb: float


@dataclass
class ModelProfile:
    """Model metadata for reporting."""
    name: str
    num_parameters: int
    dtype: str
    device: str
    load_time_s: float


class HFModelProvider:
    """
    HuggingFace model provider with built-in performance instrumentation.

    Supports:
    - Automatic device selection (MPS > CUDA > CPU)
    - Memory tracking via torch profiling
    - Configurable generation parameters

    Usage:
        provider = HFModelProvider("Qwen/Qwen2.5-0.5B-Instruct")
        result = provider.generate("What is 2+2?", max_new_tokens=128)
        print(result.text, result.tokens_per_second)
    """

    def __init__(
        self,
        model_name: str,
        device: Optional[str] = None,
        torch_dtype: Optional[torch.dtype] = None,
        trust_remote_code: bool = True,
    ):
        self.model_name = model_name
        self.device = device or self._auto_device()
        self.torch_dtype = torch_dtype or self._auto_dtype()

        t0 = time.time()
        print(f"Loading {model_name} on {self.device} ({self.torch_dtype})...")

        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name, trust_remote_code=trust_remote_code
        )
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            dtype=self.torch_dtype,  
            device_map=self.device if self.device == "auto" else None,
            trust_remote_code=trust_remote_code,
        )
        if self.device != "auto":
            self.model = self.model.to(self.device)
        self.model.eval()

        load_time = time.time() - t0
        num_params = sum(p.numel() for p in self.model.parameters())

        self.profile = ModelProfile(
            name=model_name,
            num_parameters=num_params,
            dtype=str(self.torch_dtype),
            device=self.device,
            load_time_s=round(load_time, 2),
        )
        print(
            f"✓ Loaded {model_name} | "
            f"{num_params / 1e6:.0f}M params | "
            f"{load_time:.1f}s"
        )

    def generate(
        self,
        prompt: str,
        max_new_tokens: int = 256,
        temperature: float = 0.1,
        do_sample: bool = True,
        system_prompt: Optional[str] = None,
    ) -> GenerationResult:
        """
        Generate a response with full performance instrumentation.

        For chat models, uses the tokenizer's chat template.
        For base models, uses raw prompt.
        """
        # Build input
        input_text = self._build_input(prompt, system_prompt)
        inputs = self.tokenizer(input_text, return_tensors="pt").to(self.model.device)
        input_len = inputs["input_ids"].shape[1]

        # Track memory baseline
        if self.device == "cuda":
            torch.cuda.reset_peak_memory_stats()
            mem_before = torch.cuda.memory_allocated() / 1e6
        else:
            mem_before = 0

        # Generate with timing
        t_start = time.time()
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                temperature=max(temperature, 0.01),  # Avoid 0
                do_sample=do_sample,
                pad_token_id=self.tokenizer.pad_token_id,
            )
        t_end = time.time()

        # Decode only new tokens
        new_tokens = outputs[0][input_len:]
        output_text = self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
        output_len = len(new_tokens)

        # Memory tracking
        if self.device == "cuda":
            peak_mem = torch.cuda.max_memory_allocated() / 1e6
        else:
            peak_mem = 0  # MPS/CPU don't expose this cleanly

        latency = t_end - t_start
        tps = output_len / latency if latency > 0 else 0

        return GenerationResult(
            text=output_text,
            input_tokens=input_len,
            output_tokens=output_len,
            latency_s=round(latency, 4),
            time_to_first_token_s=round(latency / max(output_len, 1), 4),  # Approximation
            tokens_per_second=round(tps, 2),
            peak_memory_mb=round(peak_mem, 1),
        )

    def _build_input(self, prompt: str, system_prompt: Optional[str] = None) -> str:
        """Build input using chat template if available, else raw prompt."""
        if hasattr(self.tokenizer, "chat_template") and self.tokenizer.chat_template:
            messages = []
            if system_prompt:
                messages.append({"role": "system", "content": system_prompt})
            messages.append({"role": "user", "content": prompt})
            return self.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        else:
            prefix = f"{system_prompt}\n\n" if system_prompt else ""
            return f"{prefix}{prompt}"

    def _auto_device(self) -> str:
        if torch.cuda.is_available():
            return "cuda"
        return "cpu"

    def _auto_dtype(self) -> torch.dtype:
        if self.device == "cuda":
            return torch.bfloat16
        return torch.float32

    def unload(self):
        """Free model memory."""
        del self.model
        del self.tokenizer
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        print(f"✓ Unloaded {self.model_name}")
