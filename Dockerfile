# Research Paper Q&A — API container
#
# NOTE: Ollama is NOT in this container. It runs natively on the Mac host
# (`ollama serve` on the M3) for Apple Silicon / Metal compatibility. The API
# container reaches it via `host.docker.internal:11434` (see docker-compose.yml,
# OLLAMA_BASE_URL). On macOS, host.docker.internal resolves to the host machine.
#
# NOTE: MLX LoRA fine-tuning is HOST-ONLY. It requires Apple Silicon / Metal and
# is not containerized — run `python cli/finetune.py` on the Mac host, not here.
# This image serves the FastAPI app + UI and performs RAG over the prebuilt
# FAISS indexes (mounted in from the host).

FROM python:3.11-slim
WORKDIR /app
RUN apt-get update && apt-get install -y gcc g++ && rm -rf /var/lib/apt/lists/*
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt || true
COPY . .
CMD ["uvicorn", "src.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
