# Theory Questions: FAISS Semantic Search

## Q1. What is the difference between `IndexFlatL2` and `IndexFlatIP`? When would you use each?

- `IndexFlatL2` compares vectors using Euclidean distance (FAISS returns **squared** L2 distance). A smaller distance means the vectors are closer.
- `IndexFlatIP` compares vectors using the inner product. A larger inner-product score means a stronger match.

Use `IndexFlatL2` when distance-based comparison is appropriate. Use `IndexFlatIP` for inner-product ranking. If vectors are L2-normalized before using `IndexFlatIP`, inner product equals cosine similarity, so it is commonly used for cosine-similarity search.

Both `IndexFlatL2` and `IndexFlatIP` are **exact, flat indexes**: they compare the query against every stored vector. They do not use approximate nearest-neighbour search.

## Q2. Why do we normalise embeddings before adding them to FAISS when we want cosine similarity?

Cosine similarity measures the angle between two vectors and is independent of their magnitudes:

`cosine_similarity(x, y) = (x · y) / (||x|| ||y||)`

When vectors are L2-normalized, their magnitudes become 1. Therefore, their inner product equals cosine similarity.

For normalized vectors, squared L2 distance and cosine similarity are related:

`||x - y||² = 2 - 2 cosine_similarity(x, y)`

This means searching by minimum squared L2 distance gives the same ranking as searching by maximum cosine similarity. The query vector must also be normalized.

## Q3. FAISS uses ANN (Approximate Nearest Neighbour) search. What does “approximate” mean and why is it acceptable?

FAISS supports both exact and approximate indexes. **Approximate nearest-neighbour (ANN)** methods aim to find vectors that are very close to the true nearest neighbours without necessarily checking every vector or guaranteeing the exact top results.

ANN can reduce search time and memory or computation costs on very large datasets. A small possibility of missing the exact nearest neighbour is often acceptable when the retrieved results are still highly relevant.

Important clarification for this assignment: `IndexFlatL2(384)` is an **exact** index, not an ANN index. It scans all indexed vectors and returns exact nearest neighbours according to squared L2 distance. FAISS has other index types that support approximate search, such as IVF and HNSW-based indexes.
