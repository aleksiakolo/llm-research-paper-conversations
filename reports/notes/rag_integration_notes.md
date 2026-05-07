# RAG Integration and Fine-Tuning Preparation Notes

This stage moves the project from a cleaned research-paper dataset to a first retrieval-augmented prototype.

The main design decision is to implement retrieval-augmented generation before full fine-tuning. Full language-model fine-tuning is deferred because the project does not yet have enough high-quality human-written conversation data. Instead, the pipeline creates synthetic conversation-style examples from paper abstracts, which can support later fine-tuning experiments.

The implemented retrieval baseline uses TF-IDF vectors and cosine similarity over paper titles, abstracts, and readable domain labels. This provides a lightweight vector-search baseline that can run locally and produce interpretable retrieval scores.

The RAG prototype retrieves the top papers for each natural-language query and generates a grounded template answer using only retrieved paper metadata and abstracts. This gives the project an end-to-end retrieval-to-answer workflow without relying on unsupported model memory.

The outputs include a retrieval corpus, retrieval results, retrieval evaluation metrics, RAG demo outputs, synthetic conversation examples, model selection notes, and visual diagnostics.
