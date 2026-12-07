# FAISS Mini Semantic Search Engine

A small semantic search CLI using Sentence Transformers and FAISS.

## Setup

Create and activate a Python virtual environment if desired, then install:

```bash
pip install -r requirements.txt
```

## Run

```bash
python semantic_search.py
```

The script:
1. Embeds 10 knowledge-base sentences using `sentence-transformers/all-MiniLM-L6-v2`.
2. Prints the embedding shape (expected `(10, 384)`).
3. L2-normalizes the embeddings and adds them to `faiss.IndexFlatL2(384)`.
4. Prints the number of indexed vectors.
5. Runs three example queries and prints the top 3 matches.
6. Starts an interactive prompt. Enter `exit` to quit.

## Score interpretation

The displayed score is the squared L2 distance returned by FAISS. Since the vectors are normalized, lower distance means greater cosine similarity. The `IndexFlatL2` index performs exact search; it is not an approximate-nearest-neighbour index.

Theory answers are in `theory_answers.md`.
