# RAG evaluation

Checkpoint: `artifacts/finetune/final`  
Corpus: 3,965 passages · 200 validation examples · top-k = 3


## Retrieval quality

- Recall@3: **87.5%**
- Recall@1: **76.0%**


## Response perplexity by condition

| Condition | Loss | Perplexity | vs no-context |
|---|---:|---:|---:|
| No context (recall from parameters) | 3.2486 | 25.75 | -- |
| BM25-retrieved context | 2.6396 | 14.01 | -45.6% |
| Gold context (oracle upper bound) | 1.9696 | 7.17 | -72.2% |
