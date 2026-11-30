SemanticSearch — Semantic Search & Personalized Recommendations
A Python backend for hybrid document retrieval and personalized content discovery. The service combines BM25 keyword ranking with semantic vector search and recommends unseen documents using individual user interactions.

Stack: Python 3.11 · FastAPI · PostgreSQL · pgvector · Sentence Transformers · scikit-learn · Docker Compose · Pytest
Features
- Hybrid retrieval with weighted score fusion and Reciprocal Rank Fusion (RRF).
- Semantic embeddings from sentence-transformers/all-MiniLM-L6-v2 (384 dimensions).
- PostgreSQL vector storage with pgvector; SQLite mode for local development.
- Personalized recommendations based on views, likes and bookmarks, with optional domain filtering.
- Persistent user profiles and interaction history; idempotent interaction writes using a composite primary key.
- Popularity-based fallback for users without a usable preference profile.
- Optional learned re-ranking using a scikit-learn logistic regression model.
- FastAPI request validation, Swagger documentation and automated tests.
- Offline evaluation tools for Recall@K and NDCG@K, including MovieLens 100K and BEIR SciFact benchmarks.
Architecture
```mermaid
flowchart TD
    A[Client / Swagger UI] --> B[FastAPI]
    B --> C[BM25 index]
    B --> D[Query embedding]
    D --> E[PostgreSQL / pgvector]
    C --> F[Hybrid score fusion]
    E --> F
    F --> H[Ranked search results]
    C --> G[Optional ML re-ranker of BM25 candidates]
    G --> H
    B --> I[User interaction store]
    I --> J[Weighted user embedding]
    J --> K[Cosine similarity and candidate filtering]
    K --> L[Personalized recommendations]
```
Search combines lexical and vector candidates using either normalized weighted scores or RRF. Recommendations use a separate content-based algorithm: each user profile is the weighted mean of embeddings of documents they have interacted with. Views, likes and bookmarks have weights 1, 3 and 4 respectively. Previously interacted documents are excluded, and candidates are ranked by cosine similarity. Users without a usable profile receive popularity-ranked results.

The search vector store uses pgvector with an HNSW cosine-distance index in Docker mode. BM25 is computed in Python. The optional domain filter applies to personalized recommendations in memory; the search API does not currently expose SQL metadata filtering. Personalized ranking currently computes exact cosine similarities over in-memory document embeddings. It is not collaborative filtering or approximate nearest-neighbor recommendation retrieval.
Quick start
Prerequisites: Docker Desktop (or Docker Engine with Compose), Git, internet access for the initial dependency and embedding-model downloads.
git clone https://github.com/divyanshu7077/SemanticSearch.git
cd SemanticSearch
docker compose up --build
The Dockerfile installs CPU-only PyTorch (2.9.1) on Python 3.11. Docker Compose starts the API and PostgreSQL with pgvector; no GPU is required. Open:
- Swagger UI: http://localhost:8000/docs
- Health check: http://localhost:8000/health
- Example search: http://localhost:8000/search?q=machine%20learning&top_k=5
The bundled demo corpus contains 440 generated documents. The local deployment has been exercised with PostgreSQL and the Sentence Transformers backend (440 documents loaded and hybrid search responses verified). An untrained optional re-ranker does not prevent standard search from working.

To stop the services, press Ctrl+C or run docker compose down. Named volumes retain database and model-cache data unless explicitly removed.
REST API
Method	Endpoint	Purpose
GET	/health	Service, embedding and storage status
GET	/search	Hybrid keyword and semantic retrieval
GET	/recommend	Similar documents for a given doc_id
POST	/users	Create an anonymous user profile
POST	/interactions	Record a view, like or bookmark
GET	/users/{user_id}/interactions	Read a user's interaction history
GET	/users/{user_id}/recommendations	Personalized recommendations


Search example
curl 'http://localhost:8000/search?q=machine%20learning&top_k=5&alpha=0.5&method=weighted'
alpha controls the BM25 weight (1 = lexical scoring, 0 = vector scoring). Set method=rrf for rank fusion, which ignores alpha. Results expose the combined score, BM25 score and vector similarity separately.
Personalized recommendation example
Create a user:
curl -X POST http://localhost:8000/users
Copy the returned user_id. Replace USER_ID below with that value:
curl -X POST http://localhost:8000/interactions \
  -H 'Content-Type: application/json' \
  -d '{"user_id":"USER_ID","doc_id":"technology-machine-learning-001","action":"like"}'

curl 'http://localhost:8000/users/USER_ID/recommendations?top_k=5&domain=technology'
The response includes strategy (personalized or popular) and ranked recommendations. Repeating an identical user-document-action combination does not duplicate it.
Evaluation and testing
The demo corpus and bundled evaluation judgments are synthetic. External benchmark runners are included to support separate, reproducible evaluation on real-world datasets; benchmark scores are not asserted here. The existing eval/results.json contains historical synthetic results from the upstream implementation, not a newly measured benchmark for this version.
Dataset	Evaluation
MovieLens 100K	Personalized ranking vs. popularity baseline using a chronological split
BEIR SciFact	BM25 vs. vector search vs. RRF hybrid retrieval


Download and extract the datasets to data/real_benchmarks/ml-100k and data/real_benchmarks/scifact respectively, following their usage terms. For local evaluation and tests, install the dependencies in a Python 3.11 virtual environment as described in the [Implementation Guide](IMPLEMENTATION_GUIDE.md), then run:
python eval/run_real_eval.py movielens data/real_benchmarks/ml-100k --k 10
python eval/run_real_eval.py scifact data/real_benchmarks/scifact --k 10
python -m pytest -q
Recall@K measures relevant items retrieved; NDCG@K measures ranking quality with greater emphasis on higher positions. Tests cover retrieval, ranking metrics, persistence, recommendation behavior and API contracts.

To train the optional re-ranker locally:
python scripts/generate_click_data.py
python scripts/train_reranker.py
Restart the API to load the trained model. The API returns HTTP 400 if re-ranking is requested before training. If using Docker, rebuild the image after training so that the model files are included. Training uses generated click data, not real production user interactions.
Project structure
src/semantic_search/
    api.py                 FastAPI endpoints and application lifecycle
    bm25.py                Lexical ranking
    embeddings.py          Sentence Transformer encoding
    hybrid_retriever.py   Weighted and RRF fusion
    vector_store.py       pgvector and SQLite storage
    personalization.py    Interaction persistence and user ranking
    reranker.py           Optional learned ranking
    metrics.py            Retrieval evaluation metrics
scripts/                  Corpus and re-ranker utilities
eval/                     Synthetic and external benchmark runners
tests/                    Unit and API tests
data/                     Bundled demonstration corpus
models/                   Optional generated model artifacts
Dockerfile                API container image
docker-compose.yml        API and database services
Scope and future work
This is a local portfolio backend rather than a production service. Authentication and authorization, incremental indexing, recommendation time decay and scalable vector candidate retrieval for personalization are future improvements. The Compose configuration uses development database credentials and exposes database and API ports; do not expose the service publicly or store sensitive user data in it.
