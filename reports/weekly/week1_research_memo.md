# Week 1 Research Memo: Language Models for Research Paper Conversations

## Objective

The goal of this project is to build a system that helps users ask natural-language questions about research papers and receive useful, grounded answers. The project starts with research paper metadata and abstracts, then gradually moves toward preprocessing, retrieval, and eventually retrieval-augmented generation or fine-tuning.

## Literature Review Summary

The foundation of the project is the Transformer architecture, which replaced recurrent and convolutional sequence models with attention-based modeling. This architecture made it easier to train large models in parallel and became the basis for later language models.

BERT-style models demonstrated the value of bidirectional pretraining for language understanding tasks. This is useful for research paper understanding because many tasks require semantic matching, classification, and representation learning rather than only text generation.

GPT-style models demonstrated that large autoregressive language models can perform many tasks from prompts and examples. This motivates using LLMs to generate paper summaries, answer questions, and create synthetic conversational data.

Retrieval-Augmented Generation is especially relevant for this project because research papers are long and factual. Instead of relying only on the model's internal parameters, a RAG system retrieves relevant paper passages and conditions the generated answer on that retrieved context.

Dense retrieval is also important because keyword overlap is often insufficient for scientific questions. Semantic embedding models can retrieve papers or passages that are conceptually related to a query even when the exact words differ.

Parameter-efficient fine-tuning methods such as LoRA are relevant as a later extension. Full fine-tuning of large models can be expensive, but LoRA makes adaptation more practical by training only a small number of additional parameters.

## Design Decision

For this project, the first implementation should be RAG-first rather than fine-tuning-first. RAG is more feasible within limited compute and provides stronger grounding because the system can cite or retrieve specific papers/passages. Fine-tuning can be added later if the project collects enough high-quality question-answer conversations.

## Week 1 Outcome

Week 1 focused on understanding the research space and collecting an initial dataset from arXiv. The collected dataset includes paper titles, abstracts, authors, publication years, categories, URLs, and query matches. Initial exploratory analysis examines topic coverage, publication-year distribution, search-query coverage, and abstract length distribution.

## Implications for Week 2

Week 2 should clean and standardize this dataset, remove incomplete records, create train/validation/test splits, and convert abstracts into smaller retrievable units. The main goal is to prepare a clean dataset that can support retrieval experiments in Week 3.
