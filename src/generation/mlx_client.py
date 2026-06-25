"""
src/generation/mlx_client.py
============================
Local inference against the LoRA-fine-tuned model via MLX (Apple Silicon / Metal).

Why this exists:
    The "Fine-tuned" and "Combined" chatbot modes must answer from the LoRA-adapted
    model, not the base model. Ollama serves the *base* Llama 3.2 3B; the MLX LoRA
    adapter (trained by cli/finetune.py into models/finetuned_ophthalmology/) is a
    safetensors adapter over mlx-community/Llama-3.2-3B-Instruct-4bit. This client
    loads that base + adapter through mlx_lm and exposes the SAME interface as
    OllamaClient.generate() -> (answer, elapsed_seconds, token_count), so the API
    can swap generators by mode with no other change.

    Design:
      - Lazy load: the ~2 GB model is only loaded on the first fine-tuned request,
        so the server starts fast and base/RAG modes never pay for it.
      - Graceful: available() is False on non-Apple-Silicon or when no adapter has
        been trained yet, letting callers fall back to the base model cleanly.
      - Error convention: generate() returns an "<error: ...>" string on failure,
        matching OllamaClient so downstream fallbacks behave identically.
"""

import os
import platform
import time


class MLXClient:
    """Generate with the LoRA-fine-tuned model via mlx_lm (loaded lazily)."""

    def __init__(
        self,
        base_model: str,
        adapter_path: str,
        temperature: float = 0.1,
        max_tokens: int = 512,
    ):
        """Store config; the heavy model load is deferred to the first generate()."""
        self.base_model = base_model
        self.adapter_path = adapter_path
        self.temperature = temperature
        self.max_tokens = max_tokens
        self._model = None
        self._tokenizer = None

    def available(self) -> bool:
        """True iff this is Apple Silicon and a trained adapter exists on disk."""
        # MLX runs only on Metal (arm). Without that, or without a trained adapter,
        # the fine-tuned modes must fall back to the base model.
        if platform.processor() != "arm":
            return False
        return os.path.exists(os.path.join(self.adapter_path, "adapters.safetensors"))

    def _ensure_loaded(self) -> None:
        """Load the base model + LoRA adapter into memory once."""
        if self._model is not None:
            return
        from mlx_lm import load

        print(f"[mlx] Loading {self.base_model} + adapter {self.adapter_path} ...")
        self._model, self._tokenizer = load(self.base_model, adapter_path=self.adapter_path)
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

            # Render the chat template to a plain string; mlx_lm.generate tokenizes it.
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
