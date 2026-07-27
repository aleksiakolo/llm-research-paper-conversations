"""LangChain RAG chains (RetrievalQA and conversational) over the LangChain FAISS index."""

import os

from langchain_classic.chains import ConversationalRetrievalChain, RetrievalQA
from langchain_classic.memory import ConversationBufferMemory
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import PromptTemplate
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_openai import ChatOpenAI
from pydantic import SecretStr

_QA_PROMPT = PromptTemplate(
    input_variables=["context", "question"],
    template=(
        "You are a research assistant. Use context to answer accurately. "
        "If context doesn't contain the answer, say so.\n\nContext:\n{context}\n\n"
        "Question: {question}\n\nAnswer:"
    ),
)


def _build_embeddings(config) -> HuggingFaceEmbeddings:
    # Prefer the Metal GPU, but it raises on machines without Metal, so degrade to CPU.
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
    index_dir = f"{config.index.faiss_dir}/{knowledge_base}/langchain"
    if not os.path.exists(f"{index_dir}/index.faiss"):
        raise FileNotFoundError(
            f"No LangChain index at {index_dir}. "
            f"Run: python cli/build_index.py --kb {knowledge_base}"
        )

    embeddings = _build_embeddings(config)
    # We built this index ourselves, so trusting its pickle is fine.
    vectorstore = FAISS.load_local(index_dir, embeddings, allow_dangerous_deserialization=True)
    retriever = vectorstore.as_retriever(search_kwargs={"k": config.index.top_k_retrieval})

    # api_key is ignored by Ollama's OpenAI-compatible endpoint but required by the client.
    llm = ChatOpenAI(
        base_url=config.generation.ollama_base_url,
        api_key=SecretStr("ollama"),
        model=config.generation.model_name,
        temperature=config.generation.temperature,
        max_completion_tokens=config.generation.max_tokens,
    )
    return retriever, llm


def build_rag_chain(knowledge_base: str = "papers", config=None) -> RetrievalQA:
    if config is None:
        from src.config import load_config

        config = load_config()
    retriever, llm = _load_components(config, knowledge_base)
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
    if config is None:
        from src.config import load_config

        config = load_config()
    retriever, llm = _load_components(config, knowledge_base)
    # output_key disambiguates the answer from source_documents for memory storage.
    memory = ConversationBufferMemory(
        memory_key="chat_history", return_messages=True, output_key="answer"
    )
    return ConversationalRetrievalChain.from_llm(
        llm=llm,
        retriever=retriever,
        memory=memory,
        return_source_documents=True,
    )
