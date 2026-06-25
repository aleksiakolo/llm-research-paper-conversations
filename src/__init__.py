"""Research Paper Q&A — source package.

Sub-packages:
    scraper      arXiv scraping + PDF parsing + text cleaning
    indexing     chunking, embedding, FAISS vector store
    finetuning   MLX LoRA data prep / training / quantization notes
    rag          retrieval + LangChain RAG chains
    generation   Ollama LLM client
    evaluation   retrieval / generation / RAG / efficiency metrics
    api          FastAPI app + embedded single-page UI
"""

__version__ = "0.1.0"
