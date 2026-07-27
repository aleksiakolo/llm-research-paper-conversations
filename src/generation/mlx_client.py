"""Local inference against the LoRA-fine-tuned model via MLX (Apple Silicon)."""

import os
import platform
import time
from typing import Any


class MLXClient:
    """Generate with the LoRA-fine-tuned model via mlx_lm (loaded lazily)."""

    def __init__(
        self,
        base_model: str,
        adapter_path: str,
        temperature: float = 0.1,
        max_tokens: int = 512,
    ):
        self.base_model = base_model
        self.adapter_path = adapter_path
        self.temperature = temperature
        self.max_tokens = max_tokens
        self._model: Any = None
        self._tokenizer: Any = None

    def available(self) -> bool:
        # MLX only runs on Metal (arm); without that or a trained adapter, callers
        # fall back to the base model.
        if platform.processor() != "arm":
            return False
        return os.path.exists(os.path.join(self.adapter_path, "adapters.safetensors"))

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        from mlx_lm import load

        print(f"[mlx] Loading {self.base_model} + adapter {self.adapter_path} ...")
        # load() returns a 3-tuple only when return_config=True, which we don't pass;
        # index instead of unpacking so the type-checker doesn't assume that branch.
        loaded = load(self.base_model, adapter_path=self.adapter_path)
        self._model, self._tokenizer = loaded[0], loaded[1]
        print("[mlx] Fine-tuned model ready.")

    def generate(self, prompt: str, system_prompt: str = "") -> tuple[str, float, int]:
        """Generate an answer; returns (answer, elapsed_seconds, token_count)."""
        start = time.time()
        try:
            self._ensure_loaded()
            from mlx_lm import generate as mlx_generate
            from mlx_lm.sample_utils import make_sampler

            messages = []
            if system_prompt:
                messages.append({"role": "system", "content": system_prompt})
            messages.append({"role": "user", "content": prompt})

            text = self._tokenizer.apply_chat_template(
                messages, add_generation_prompt=True, tokenize=False
            )
            sampler = make_sampler(temp=self.temperature)
            answer = mlx_generate(
                self._model,
                self._tokenizer,
                prompt=text,
                max_tokens=self.max_tokens,
                sampler=sampler,
                verbose=False,
            )
            elapsed = time.time() - start
            token_count = len(self._tokenizer.encode(answer))
            return answer.strip(), elapsed, token_count
        except Exception as error:  # noqa: BLE001 — surface as an error string, never crash
            elapsed = time.time() - start
            print(f"[mlx] Generation failed: {error}")
            return (f"<error: mlx generation failed ({error})>", elapsed, 0)
