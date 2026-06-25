"""
src/rag/chain.py
================
LangChain RAG chains built over the LangChain-flavored FAISS index.

Why this exists:
    This is the LangChain sibling of src/rag/retriever.py. Where the retriever
    speaks raw TextChunk objects for evaluation, this module wires up LangChain's
    RetrievalQA (single-turn) and ConversationalRetrievalChain (multi-turn, with
    memory) so the chat/API layers get source-cited answers with minimal glue.

    Two deliberate constraints:
      - It reads the LangChain index from faiss_indexes/{kb}/langchain/, which is
        a DIFFERENT file format than the native store's faiss_indexes/{kb}/. The
        two are built and loaded separately; mixing them up is the classic bug.
      - Embeddings try Apple Silicon's "mps" device first (this runs on an M3) and
        fall back to CPU so the import never hard-fails on machines without Metal.
"""

import os

from langchain_classic.chains import ConversationalRetrievalChain, RetrievalQA
from langchain_classic.memory import ConversationBufferMemory
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import PromptTemplate
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_openai import ChatOpenAI

# Single-turn prompt: keeps the model honest about what the context does and
# does not support, so it abstains instead of hallucinating beyond the chunks.
_QA_PROMPT = PromptTemplate(
    input_variables=["context", "question"],
    template=(
        "You are a research assistant. Use context to answer accurately. "
        "If context doesn't contain the answer, say so.\n\nContext:\n{context}\n\n"
        "Question: {question}\n\nAnswer:"
    ),
)


def _build_embeddings(config) -> HuggingFaceEmbeddings:
    """Build sentence-transformer embeddings on MPS, falling back to CPU on error."""
    # MPS = Apple's Metal GPU. It's the fast path on this M3 box, but it can raise
    # on machines without Metal support, so we degrade gracefully to CPU instead
    # of letting an import-time failure take down the whole RAG layer.
    try:
        return HuggingFaceEmbeddings(
            model_name=config.index.embedding_model, model_kwargs={"device": "mps"}
        )
    except Exception as error:  # noqa: BLE001 — any backend error should fall back
        print(f"[chain] MPS embeddings unavailable ({error}); falling back to CPU.")
        return HuggingFaceEmbeddings(
            model_name=config.index.embedding_model, model_kwargs={"device": "cpu"}
        )


def _load_components(config, knowledge_base: str):
    """Load (retriever, llm) for a knowledge base; shared by both chain builders."""
    index_dir = f"{config.index.faiss_dir}/{knowledge_base}/langchain"
    # Guard up front with an actionable hint: a missing index here means the build
    # step never ran for this KB, which is by far the most common failure.
    if not os.path.exists(f"{index_dir}/index.faiss"):
        raise FileNotFoundError(
            f"No LangChain index at {index_dir}. "
            f"Run: python cli/build_index.py --kb {knowledge_base}"
        )

    embeddings = _build_embeddings(config)
    # allow_dangerous_deserialization: the index is one we built ourselves, so
    # trusting its pickle is fine — it would otherwise refuse to load at all.
    vectorstore = FAISS.load_local(index_dir, embeddings, allow_dangerous_deserialization=True)
    retriever = vectorstore.as_retriever(search_kwargs={"k": config.index.top_k_retrieval})

    # api_key is required by the client but ignored by Ollama; "ollama" is the
    # conventional placeholder for its OpenAI-compatible endpoint.
    llm = ChatOpenAI(
        base_url=config.generation.ollama_base_url,
        api_key="ollama",
        model=config.generation.model_name,
        temperature=config.generation.temperature,
        max_tokens=config.generation.max_tokens,
    )
    return retriever, llm


def build_rag_chain(knowledge_base: str = "papers", config=None) -> RetrievalQA:
    """Build a single-turn RetrievalQA chain over the KB's LangChain FAISS index."""
    if config is None:
        from src.config import load_config

        config = load_config()
    retriever, llm = _load_components(config, knowledge_base)
    # "stuff" packs all retrieved chunks into one prompt — fine for top_k=5 and the
    # simplest chain that returns sources alongside the answer.
    return RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=retriever,
        return_source_documents=True,
        chain_type_kwargs={"prompt": _QA_PROMPT},
    )


def build_conversational_rag_chain(
    knowledge_base: str = "papers", config=None
) -> ConversationalRetrievalChain:
    """Build a multi-turn conversational RAG chain with buffered chat memory."""
    if config is None:
        from src.config import load_config

        config = load_config()
    retriever, llm = _load_components(config, knowledge_base)
    # output_key="answer" is required because return_source_documents adds a
    # second output ("source_documents"); memory needs to know which one to store.
    memory = ConversationBufferMemory(
        memory_key="chat_history", return_messages=True, output_key="answer"
    )
    return ConversationalRetrievalChain.from_llm(
        llm=llm,
        retriever=retriever,
        memory=memory,
        return_source_documents=True,
    )
