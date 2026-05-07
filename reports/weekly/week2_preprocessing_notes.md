# Week 2 Notes: Data Preprocessing and Understanding

Week 2 focused on transforming the initial arXiv metadata collection into a cleaner and more analysis-ready dataset.

The preprocessing pipeline normalized title and abstract text, removed small metadata artifacts, recalculated word counts, estimated sentence counts, added readable domain labels, and created keyword indicators related to language models, retrieval, question answering, and fine-tuning.

The cleaning step removed records with missing required fields and filtered papers with abstracts that were too short or unusually long for the initial abstract-level retrieval setting. Since this stage uses arXiv abstracts rather than full PDF text, full-section removal such as references and acknowledgments is deferred to a later full-text extraction stage.

The final output includes a cleaned dataset, train/validation/test splits, preprocessing audit tables, keyword summaries, domain summaries, and visualizations. These outputs prepare the project for Week 3, where the cleaned abstracts can be embedded and used in a semantic retrieval baseline.
