"""Minimal requests-based client for an Ollama OpenAI-compatible API."""

import time

import requests

# Specific to this client's "answer from retrieved chunks" task, so kept separate
# from the general system prompt in GenerationConfig.
_RAG_SYSTEM_PROMPT = (
    "You are a research assistant. Answer the user's question using only the "
    "provided context. Be precise and cite ideas faithfully. If the context "
    "does not contain enough information, say so plainly."
)


class OllamaClient:
    def __init__(
        self,
        base_url: str = "http://localhost:11434/v1",
        model: str = "llama3.2:3b",
        temperature: float = 0.1,
        max_tokens: int = 512,
    ):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self._check_connection()

    def _check_connection(self) -> None:
        # Model listing is a native Ollama route at /api/tags, not under /v1.
        tags_url = self.base_url[: -len("/v1")] if self.base_url.endswith("/v1") else self.base_url
        tags_url = tags_url.rstrip("/") + "/api/tags"
        try:
            response = requests.get(tags_url, timeout=10)
            response.raise_for_status()
            tags = response.json().get("models", [])
            available = [m.get("name", "") for m in tags]
            if self.model not in available:
                print(f"Model '{self.model}' not found. Run: ollama pull {self.model}")
            else:
                print(f"[llm] Connected to Ollama; model '{self.model}' is available.")
        except requests.exceptions.RequestException:
            print(f"Could not reach Ollama at {self.base_url}. Run: ollama serve")

    def generate(self, prompt: str, system_prompt: str = "") -> tuple[str, float, int]:
        # Omit the system turn entirely when none is given; an empty one can still
        # nudge small models.
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }

        start = time.time()
        try:
            response = requests.post(f"{self.base_url}/chat/completions", json=payload, timeout=120)
            response.raise_for_status()
            data = response.json()
            elapsed = time.time() - start
            answer = data["choices"][0]["message"]["content"]
            # usage is best-effort; some backends omit it.
            token_count = data.get("usage", {}).get("completion_tokens", 0)
            return answer, elapsed, token_count
        except requests.exceptions.RequestException as error:
            elapsed = time.time() - start
            print(f"[llm] Request failed: {error}")
            print(f"[llm] Fix: confirm Ollama is up (ollama serve) and '{self.model}' is pulled.")
            return (f"<error: could not generate ({error})>", elapsed, 0)
        except (KeyError, ValueError) as error:
            elapsed = time.time() - start
            print(f"[llm] Unexpected response from server: {error}")
            return (f"<error: malformed response ({error})>", elapsed, 0)

    def generate_with_context(
        self, question: str, context_chunks: list[str]
    ) -> tuple[str, float, int]:
        numbered = "\n".join(f"[{i + 1}] {chunk}" for i, chunk in enumerate(context_chunks))
        prompt = (
            "Use the following context to answer. If insufficient, say so.\n\n"
            f"Context:\n{numbered}\n\n"
            f"Question: {question}"
        )
        return self.generate(prompt, system_prompt=_RAG_SYSTEM_PROMPT)
