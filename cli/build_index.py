"""
cli/build_index.py
==================
Parse a knowledge base's PDFs, chunk them, and build BOTH vector indexes.

Why two indexes:
    - The native FaissStore (faiss_indexes/<kb>/) backs the lightweight
      Retriever used by evaluation and the notebooks.
    - A LangChain FAISS index (faiss_indexes/<kb>/langchain/) backs the
      RetrievalQA chain used by the API and the RAG experiments.
    They are kept in separate directories so their files never collide.

Usage:
    python cli/build_index.py --kb papers
    python cli/build_index.py --kb prior_auth
    python cli/build_index.py --kb papers --rebuild   # force a fresh build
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
from src.scraper.pdf_parser import ParsedDocument, parse_directory

# A markdown-style "## Heading" line marks a section boundary in a plain-text
# knowledge base (e.g. data/ophthalmology/*.txt). We split on these so each
# section gets its own retrievable chunks with a meaningful `section` label.
_TXT_HEADING_RE = re.compile(r"^\s{0,3}#{1,3}\s+(.+?)\s*#*\s*$", re.MULTILINE)


def parse_text_directory(directory: str) -> list[ParsedDocument]:
    """Parse every .txt file in a directory into a ParsedDocument.

    Unlike the PDF path, plain-text knowledge bases are already clean. We split
    each file on markdown "## Heading" lines so the chunker keeps section labels
    (shown in the UI's retrieved-context panel); files without headings become a
    single "Body" section. Returns [] with a hint if the directory is empty.
    """
    if not os.path.isdir(directory):
        print(f"No text directory at {directory}. Create it and add a .txt knowledge file.")
        return []

    txt_files = sorted(f for f in os.listdir(directory) if f.lower().endswith(".txt"))
    if not txt_files:
        print(f"No .txt files in {directory}.")
        return []

    docs: list[ParsedDocument] = []
    for fname in txt_files:
        path = os.path.join(directory, fname)
        with open(path, encoding="utf-8") as handle:
            text = handle.read()

        # Split on headings: positions of each "## Heading" line define sections.
        sections: list[dict] = []
        matches = list(_TXT_HEADING_RE.finditer(text))
        if matches:
            # Any preamble before the first heading becomes an intro section.
            preamble = text[: matches[0].start()].strip()
            if len(preamble) > 40:
                sections.append({"heading": "Overview", "text": preamble})
            for i, match in enumerate(matches):
                heading = match.group(1).strip()
                body_start = match.end()
                body_end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
                body = text[body_start:body_end].strip()
                if body:
                    sections.append({"heading": heading, "text": body})
        else:
            sections.append({"heading": "Body", "text": text.strip()})

        title = os.path.splitext(fname)[0]
        docs.append(
            ParsedDocument(
                title=title,
                abstract="",
                sections=sections,
                full_text=text,
                source_file=path,
                num_pages=1,
            )
        )
        print(f"[build_index] Parsed text file '{fname}' -> {len(sections)} sections.")
    return docs


# Knowledge bases that ship as plain text rather than PDFs use the text parser.
_TEXT_KBS = {"ophthalmology"}


def _source_name(doc) -> str:
    """Return a short, stable identifier for a parsed document."""
    base = os.path.basename(doc.source_file)
    name = os.path.splitext(base)[0]
    return name or doc.title[:50]


_CITE_MARK_RE = re.compile(r"\[\d+\]")


def _is_reference_chunk(text: str) -> bool:
    """Heuristic second line of defense: True if a chunk is a citation-list fragment.

    The parser already strips most bibliographies, but two-column reconstruction
    occasionally leaves a stray reference run behind. Such text is dense with
    "[N]" markers, arXiv ids, and "et al." and is useless for answering questions.
    """
    lowered = text.lower()
    bracket_cites = len(_CITE_MARK_RE.findall(text))
    if bracket_cites >= 3:
        return True
    if "arxiv:" in lowered and bracket_cites >= 1:
        return True
    return lowered.count("et al") >= 3


def build_all_chunks(docs, data_cfg) -> list:
    """Turn parsed documents into chunks, treating the abstract as its own section."""
    chunks = []
    for doc in docs:
        source = _source_name(doc)

        # The abstract is a dense, self-contained summary — index it separately
        # so a query can retrieve it directly instead of buried mid-section.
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
            if not text.strip():
                continue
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

    # Drop any citation-list fragments that slipped past the parser's bibliography
    # stripping so retrieval surfaces real prose, not reference dumps.
    kept = [chunk for chunk in chunks if not _is_reference_chunk(chunk.text)]
    dropped = len(chunks) - len(kept)
    if dropped:
        print(f"[build_index] Dropped {dropped} reference-list chunks.")
    return kept


def build_langchain_index(chunks, embedding_model, index_dir) -> None:
    """Build and save a LangChain-compatible FAISS index for the RAG chain."""
    # Imported lazily: a user only doing native retrieval shouldn't pay the
    # LangChain import cost, and it keeps this script importable without it.
    from langchain_community.vectorstores import FAISS
    from langchain_core.documents import Document
    from langchain_huggingface import HuggingFaceEmbeddings

    print("[build_index] Building LangChain FAISS index...")
    embeddings = HuggingFaceEmbeddings(model_name=embedding_model, model_kwargs={"device": "cpu"})
    lc_docs = []
    for chunk in chunks:
        metadata = {"source": chunk.source, "section": chunk.section, "chunk_id": chunk.chunk_id}
        lc_docs.append(Document(page_content=chunk.text, metadata=metadata))

    store = FAISS.from_documents(lc_docs, embeddings)
    lc_dir = os.path.join(index_dir, "langchain")
    store.save_local(lc_dir)
    print(f"[build_index] LangChain index saved to {lc_dir}")


def run_langchain_subprocess(config_path: str, kb: str) -> None:
    """Build the LangChain index in a FRESH process.

    Why a subprocess: faiss-cpu and the native FaissStore's faiss context cannot
    safely coexist with a second LangChain faiss context in the same process on
    macOS — having both live at once segfaults the interpreter. Running the
    LangChain build in its own process keeps exactly one faiss context alive at a
    time, which sidesteps the crash entirely.
    """
    print("[build_index] Building LangChain index in an isolated subprocess...")
    cmd = [sys.executable, __file__, "--config", config_path, "--kb", kb, "--_build_langchain"]
    # OMP_NUM_THREADS=1 is the load-bearing fix: faiss-cpu and torch each bring
    # their own OpenMP runtime, and embedding a large batch with both multi-
    # threaded segfaults the interpreter on macOS. Pinning OpenMP to one thread
    # makes the build deterministic and crash-free. The other two are noise guards.
    env = dict(
        os.environ,
        OMP_NUM_THREADS="1",
        KMP_DUPLICATE_LIB_OK="TRUE",
        TOKENIZERS_PARALLELISM="false",
    )
    result = subprocess.run(cmd, env=env)
    if result.returncode != 0:
        print("[build_index] WARNING: LangChain index build failed; the RAG chain/API")
        print("              will be unavailable until it succeeds. Re-run with --rebuild.")


def _build_langchain_only(config_path: str, kb: str) -> None:
    """Child-process entry: load saved chunks and build only the LangChain index."""
    config = load_config(config_path)
    index_dir = os.path.join(config.index.faiss_dir, kb)
    chunks_path = os.path.join(config.data.processed_dir, f"{kb}_chunks.json")
    if not os.path.exists(chunks_path):
        print(f"[build_index] No chunks at {chunks_path}; cannot build LangChain index.")
        return
    chunks = load_chunks(chunks_path)
    build_langchain_index(chunks, config.index.embedding_model, index_dir)


def main() -> None:
    """Parse args, build chunks, and write both FAISS indexes for a KB."""
    parser = argparse.ArgumentParser(description="Build FAISS indexes for a knowledge base.")
    parser.add_argument("--config", default="config/base.yaml")
    parser.add_argument(
        "--kb", choices=["ophthalmology", "papers", "prior_auth"], default="ophthalmology"
    )
    parser.add_argument("--rebuild", action="store_true", help="Rebuild even if an index exists.")
    # Internal: re-invoked by run_langchain_subprocess to build only the
    # LangChain index in a fresh process (see that function for why).
    parser.add_argument("--_build_langchain", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args._build_langchain:
        _build_langchain_only(args.config, args.kb)
        return

    config = load_config(args.config)
    source_dirs = {
        "papers": config.data.papers_dir,
        "prior_auth": config.data.prior_auth_dir,
        "ophthalmology": config.data.ophthalmology_dir,
    }
    source_dir = source_dirs[args.kb]
    index_dir = os.path.join(config.index.faiss_dir, args.kb)

    if os.path.exists(os.path.join(index_dir, "index.faiss")) and not args.rebuild:
        print(f"Index already exists at {index_dir}. Use --rebuild to recreate it.")
        return

    # Text knowledge bases (e.g. ophthalmology) are already-clean .txt files;
    # everything else is a directory of PDFs run through the PyMuPDF parser.
    if args.kb in _TEXT_KBS:
        print(f"[build_index] Parsing text files in {source_dir} ...")
        docs = parse_text_directory(source_dir)
    else:
        print(f"[build_index] Parsing PDFs in {source_dir} ...")
        docs = parse_directory(source_dir)
    if not docs:
        if args.kb == "papers":
            hint = "python cli/scrape.py"
        elif args.kb in _TEXT_KBS:
            hint = f"add a .txt knowledge file to {source_dir}/"
        else:
            hint = f"drop PDFs into {source_dir}/"
        print(f"No documents parsed. Add source files first: {hint}")
        return

    chunks = build_all_chunks(docs, config.data)
    if not chunks:
        print("Parsed documents produced no chunks (text too short?). Nothing to index.")
        return
    print(f"[build_index] {len(docs)} docs -> {len(chunks)} chunks")

    chunks_path = os.path.join(config.data.processed_dir, f"{args.kb}_chunks.json")
    save_chunks(chunks, chunks_path)

    # Native FaissStore index (powers Retriever + notebooks).
    store = FaissStore(config.index.embedding_model)
    store.add_chunks(chunks)
    store.save(index_dir)

    # LangChain index (powers the RetrievalQA chain + API). Built in a separate
    # process so two faiss contexts never coexist in one interpreter.
    run_langchain_subprocess(args.config, args.kb)

    print("")
    print(
        f"Done. Indexed '{args.kb}'. Next: python cli/run_experiment.py --mode rag_only --kb {args.kb}"
    )


if __name__ == "__main__":
    main()
