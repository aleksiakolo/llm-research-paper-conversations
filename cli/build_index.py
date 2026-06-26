"""Build the FAISS indexes for the papers knowledge base.

Parses the PDFs in data/papers/, chunks them, and writes two indexes under
faiss_indexes/papers/: a native FaissStore (powers the retriever) and a LangChain
index (powers the RAG chain). The LangChain build runs in a separate process
because two faiss contexts in one interpreter segfault on macOS.

    OMP_NUM_THREADS=1 python cli/build_index.py            # build if missing
    OMP_NUM_THREADS=1 python cli/build_index.py --rebuild  # force a fresh build
"""

import argparse
import os
import re
import subprocess
import sys

sys.path.insert(0, ".")

from src.config import load_config
from src.indexing.chunker import chunk_document, load_chunks, save_chunks
from src.indexing.faiss_store import FaissStore
from src.scraper.pdf_parser import parse_directory

_CITE_MARK_RE = re.compile(r"\[\d+\]")


def _source_name(doc) -> str:
    base = os.path.basename(doc.source_file)
    return os.path.splitext(base)[0] or doc.title[:50]


def _is_reference_chunk(text: str) -> bool:
    """True if a chunk looks like a citation-list fragment rather than prose. The
    parser strips most bibliographies, but stray reference runs sometimes survive
    PDF two-column reconstruction, and they're useless for answering questions."""
    lowered = text.lower()
    bracket_cites = len(_CITE_MARK_RE.findall(text))
    if bracket_cites >= 3:
        return True
    if "arxiv:" in lowered and bracket_cites >= 1:
        return True
    return lowered.count("et al") >= 3


def build_all_chunks(docs, data_cfg) -> list:
    chunks = []
    for doc in docs:
        source = _source_name(doc)
        # index the abstract as its own section so a query can hit it directly.
        if doc.abstract:
            chunks.extend(
                chunk_document(
                    doc.abstract,
                    source,
                    "Abstract",
                    data_cfg.chunk_size,
                    data_cfg.chunk_overlap,
                    data_cfg.min_chunk_size,
                )
            )
        for section in doc.sections:
            heading = section.get("heading") or "Body"
            text = section.get("text", "")
            if text.strip():
                chunks.extend(
                    chunk_document(
                        text,
                        source,
                        heading,
                        data_cfg.chunk_size,
                        data_cfg.chunk_overlap,
                        data_cfg.min_chunk_size,
                    )
                )

    kept = [c for c in chunks if not _is_reference_chunk(c.text)]
    dropped = len(chunks) - len(kept)
    if dropped:
        print(f"[build_index] Dropped {dropped} reference-list chunks.")
    return kept


def build_langchain_index(chunks, embedding_model, index_dir) -> None:
    from langchain_community.vectorstores import FAISS
    from langchain_core.documents import Document
    from langchain_huggingface import HuggingFaceEmbeddings

    print("[build_index] Building LangChain FAISS index...")
    embeddings = HuggingFaceEmbeddings(model_name=embedding_model, model_kwargs={"device": "cpu"})
    docs = [
        Document(
            page_content=c.text,
            metadata={"source": c.source, "section": c.section, "chunk_id": c.chunk_id},
        )
        for c in chunks
    ]
    store = FAISS.from_documents(docs, embeddings)
    lc_dir = os.path.join(index_dir, "langchain")
    store.save_local(lc_dir)
    print(f"[build_index] LangChain index saved to {lc_dir}")


def run_langchain_subprocess(config_path: str, kb: str) -> None:
    # build the LangChain index in a fresh process: faiss-cpu + a second faiss
    # context in one interpreter segfault on macOS, so keep one alive at a time.
    # OMP_NUM_THREADS=1 is load-bearing here for the same reason.
    print("[build_index] Building LangChain index in an isolated subprocess...")
    cmd = [sys.executable, __file__, "--config", config_path, "--kb", kb, "--_build_langchain"]
    env = dict(
        os.environ, OMP_NUM_THREADS="1", KMP_DUPLICATE_LIB_OK="TRUE", TOKENIZERS_PARALLELISM="false"
    )
    if subprocess.run(cmd, env=env).returncode != 0:
        print("[build_index] WARNING: LangChain index build failed; the RAG chain/API")
        print("              will be unavailable until it succeeds. Re-run with --rebuild.")


def _build_langchain_only(config_path: str, kb: str) -> None:
    config = load_config(config_path)
    index_dir = os.path.join(config.index.faiss_dir, kb)
    chunks_path = os.path.join(config.data.processed_dir, f"{kb}_chunks.json")
    if not os.path.exists(chunks_path):
        print(f"[build_index] No chunks at {chunks_path}; cannot build LangChain index.")
        return
    build_langchain_index(load_chunks(chunks_path), config.index.embedding_model, index_dir)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build FAISS indexes for the papers KB.")
    parser.add_argument("--config", default="config/base.yaml")
    parser.add_argument("--kb", default="papers")
    parser.add_argument("--rebuild", action="store_true", help="Rebuild even if an index exists.")
    parser.add_argument("--_build_langchain", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args._build_langchain:
        _build_langchain_only(args.config, args.kb)
        return

    config = load_config(args.config)
    source_dir = config.data.papers_dir
    index_dir = os.path.join(config.index.faiss_dir, args.kb)

    if os.path.exists(os.path.join(index_dir, "index.faiss")) and not args.rebuild:
        print(f"Index already exists at {index_dir}. Use --rebuild to recreate it.")
        return

    print(f"[build_index] Parsing PDFs in {source_dir} ...")
    docs = parse_directory(source_dir)
    if not docs:
        print("No documents parsed. Add papers first: python cli/scrape.py")
        return

    chunks = build_all_chunks(docs, config.data)
    if not chunks:
        print("Parsed documents produced no chunks (text too short?). Nothing to index.")
        return
    print(f"[build_index] {len(docs)} docs -> {len(chunks)} chunks")

    save_chunks(chunks, os.path.join(config.data.processed_dir, f"{args.kb}_chunks.json"))

    # native FaissStore index (powers the retriever)
    store = FaissStore(config.index.embedding_model)
    store.add_chunks(chunks)
    store.save(index_dir)

    # LangChain index (powers the RAG chain), built in its own process
    run_langchain_subprocess(args.config, args.kb)

    print("\nDone. Next: python cli/run_experiment.py --mode rag_only")


if __name__ == "__main__":
    main()
