"""
src/generation/llm_client.py
============================
A tiny, dependency-light client for an Ollama server's OpenAI-compatible API.

Why this exists:
    The rest of the system talks to the model in two different ways: LangChain
    chains use the heavyweight ChatOpenAI wrapper, but the evaluation harness and
    the non-LangChain RAG path want something they can call directly, time, and
    count tokens on without dragging in the whole LangChain/openai stack. This
    module is that something — just `requests` against two well-known endpoints.

    We deliberately avoid the `openai` library here. Ollama's surface we use is
    small (one GET for health, one POST for chat), so a hand-rolled client keeps
    the dependency footprint and the failure modes obvious. Every network call is
    wrapped so a missing server or unpulled model prints a fix hint instead of
    crashing the caller.
"""

import time

import requests

# Research-assistant persona used by generate_with_context. Kept here (not in
# config) because it is specific to the "answer from retrieved chunks" task this
# client performs, distinct from the general system prompt in GenerationConfig.
_RAG_SYSTEM_PROMPT = (
    "You are a research assistant. Answer the user's question using only the "
    "provided context. Be precise and cite ideas faithfully. If the context "
    "does not contain enough information, say so plainly."
)


class OllamaClient:
    """Thin requests-based wrapper over an Ollama OpenAI-compatible endpoint."""

    def __init__(
        self,
        base_url: str = "http://localhost:11434/v1",
        model: str = "llama3.2:3b",
        temperature: float = 0.1,
        max_tokens: int = 512,
    ):
        """Store connection settings and verify the server/model are reachable."""
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self._check_connection()

    def _check_connection(self) -> None:
        """Ping Ollama's native /api/tags and warn (never crash) on problems."""
        # The OpenAI-compatible routes live under /v1, but the model listing is a
        # native Ollama route at /api/tags. Strip the trailing /v1 to find it.
        tags_url = self.base_url[: -len("/v1")] if self.base_url.endswith("/v1") else self.base_url
        tags_url = tags_url.rstrip("/") + "/api/tags"
        try:
            response = requests.get(tags_url, timeout=10)
            response.raise_for_status()
            tags = response.json().get("models", [])
            available = [m.get("name", "") for m in tags]
            # Ollama reports models as "llama3.2:3b"; warn if ours is absent so the
            # user fixes it now rather than on the first (cryptic) generate call.
            if self.model not in available:
                print(f"Model '{self.model}' not found. Run: ollama pull {self.model}")
            else:
                print(f"[llm] Connected to Ollama; model '{self.model}' is available.")
        except requests.exceptions.RequestException:
            print(f"Could not reach Ollama at {self.base_url}. Run: ollama serve")

    def generate(self, prompt: str, system_prompt: str = "") -> tuple[str, float, int]:
        """Send one chat completion and return (answer, elapsed_seconds, token_count)."""
        # Only include the system turn when one was supplied — an empty system
        # message can subtly steer small models, so we omit it entirely.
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
            # usage is best-effort: some backends omit it, so default to 0 tokens
            # rather than raising on a metric we only use for reporting.
            token_count = data.get("usage", {}).get("completion_tokens", 0)
            return answer, elapsed, token_count
        except requests.exceptions.RequestException as error:
            elapsed = time.time() - start
            print(f"[llm] Request failed: {error}")
            print(f"[llm] Fix: confirm Ollama is up (ollama serve) and '{self.model}' is pulled.")
            return (f"<error: could not generate ({error})>", elapsed, 0)
        except (KeyError, ValueError) as error:
            # Malformed/empty JSON or an unexpected response shape lands here.
            elapsed = time.time() - start
            print(f"[llm] Unexpected response from server: {error}")
            return (f"<error: malformed response ({error})>", elapsed, 0)

    def generate_with_context(
        self, question: str, context_chunks: list[str]
    ) -> tuple[str, float, int]:
        """Answer a question grounded in retrieved context chunks; returns generate()'s tuple."""
        # Number the chunks so the model (and a human reading logs) can refer to
        # them positionally, mirroring the [1]/[2] convention used elsewhere.
        numbered = "\n".join(f"[{i + 1}] {chunk}" for i, chunk in enumerate(context_chunks))
        prompt = (
            "Use the following context to answer. If insufficient, say so.\n\n"
            f"Context:\n{numbered}\n\n"
            f"Question: {question}"
        )
        return self.generate(prompt, system_prompt=_RAG_SYSTEM_PROMPT)
