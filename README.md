# SemanticSearch

**Hybrid semantic search and personalized recommendation engine**

A Python backend that combines keyword-based retrieval with semantic vector search to discover relevant documents. The recommendation engine uses individual interaction history to deliver personalized content suggestions.

![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![PostgreSQL](https://img.shields.io/badge/PostgreSQL-4169E1?logo=postgresql&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-2496ED?logo=docker&logoColor=white)

## Features

- **Hybrid search:** BM25 keyword retrieval and dense vector similarity, combined using weighted score fusion or Reciprocal Rank Fusion (RRF).
- **Semantic embeddings:** 384-dimensional document and query embeddings generated using `all-MiniLM-L6-v2`.
- **Personalized recommendations:** Content-based ranking using views, likes and bookmarks, with previously interacted documents excluded.
- **Persistent user history:** PostgreSQL-backed user profiles and idempotent interaction recording.
- **Cold-start handling:** Popularity-based recommendations for users without a usable preference profile.
- **Optional ML re-ranking:** Logistic regression with TF-IDF and lexical relevance features.
- **Backend engineering:** Validated REST APIs, interactive Swagger documentation, automated tests and Docker Compose deployment.

## Tech Stack

| Component | Technology |
| --- | --- |
| Backend | Python 3.11, FastAPI, Pydantic |
| Database | PostgreSQL, pgvector, SQLite (local development) |
| Search | BM25, Sentence Transformers, cosine similarity, RRF |
| Machine learning | scikit-learn, PyTorch (CPU) |
| Testing and deployment | Pytest, Docker Compose |

## System Architecture

```mermaid
flowchart TD
    A[Client] --> B[FastAPI]
    B --> C[BM25 retrieval]
    B --> D[Query embedding]
    D --> E[PostgreSQL / pgvector]
    C --> F[Hybrid ranking]
    E --> F
    F --> G[Search results]
    C --> M[Optional ML re-ranking]
    M --> G
    B --> H[User interaction store]
    H --> I[Weighted preference vector]
    I --> J[Cosine similarity and filtering]
    J --> K[Personalized recommendations]
```

### Personalized Ranking

The recommendation engine builds a user preference vector from the embeddings of documents the user has interacted with.

| Interaction | Weight |
| --- | ---: |
| View | 1 |
| Like | 3 |
| Bookmark | 4 |

Unseen documents are ranked by cosine similarity to the weighted preference vector. Optional domain filtering narrows the candidate set. Duplicate user-document-action combinations do not inflate interaction weights.

The search pipeline uses pgvector with an HNSW index in Docker mode. Personalized ranking uses exact in-memory similarity scoring over document embeddings.

## Getting Started

**Prerequisites:** Git, Docker Desktop or Docker Engine with Compose, and an internet connection for the initial downloads.

```bash
git clone https://github.com/divyanshu7077/SemanticSearch.git
cd SemanticSearch
docker compose up --build
```

Docker Compose starts both the API and PostgreSQL. The container uses CPU-only PyTorch; a GPU is not required.

| Service | URL |
| --- | --- |
| Swagger UI | [localhost:8000/docs](http://localhost:8000/docs) |
| Health check | [localhost:8000/health](http://localhost:8000/health) |
| Example search | [Machine learning](http://localhost:8000/search?q=machine%20learning&top_k=5) |

Stop the services with `docker compose down`.

## REST API

| Method | Endpoint | Description |
| --- | --- | --- |
| GET | `/health` | Service and storage status |
| GET | `/search` | Hybrid document retrieval |
| GET | `/recommend` | Similar-document recommendations |
| POST | `/users` | Create an anonymous user profile |
| POST | `/interactions` | Record a view, like or bookmark |
| GET | `/users/{user_id}/interactions` | Retrieve interaction history |
| GET | `/users/{user_id}/recommendations` | Retrieve personalized recommendations |

### Search Example

```bash
curl 'http://localhost:8000/search?q=machine%20learning&top_k=5'
```

The response includes ranked documents, combined scores, BM25 scores and vector similarity scores. The `alpha` parameter controls the BM25 weight in weighted fusion; `method=rrf` selects rank fusion instead.

### Recommendation Example

Create a user, record an interaction, and request recommendations. Replace `USER_ID` with the ID returned by the first command.

```bash
curl -X POST http://localhost:8000/users

curl -X POST http://localhost:8000/interactions \
  -H 'Content-Type: application/json' \
  -d '{"user_id":"USER_ID","doc_id":"technology-machine-learning-001","action":"like"}'

curl 'http://localhost:8000/users/USER_ID/recommendations?top_k=5'
```

## Evaluation and Testing

The bundled demonstration corpus contains **440 synthetic documents**. Local deployment with PostgreSQL, Sentence Transformer embeddings and hybrid search has been verified.

The evaluation scripts support Recall@K and NDCG@K on the bundled synthetic dataset and the following external benchmarks:

| Dataset | Evaluation task |
| --- | --- |
| [MovieLens 100K](https://grouplens.org/datasets/movielens/100k/) | Personalized ranking vs. popularity baseline |
| [BEIR SciFact](https://github.com/beir-cellar/beir/wiki/Datasets-available) | BM25 vs. semantic vs. hybrid retrieval |

External benchmark scores are generated by running the evaluation scripts; no unverified performance numbers are claimed. The bundled `eval/results.json` contains historical upstream synthetic results.

After installing the local Python dependencies, run the test suite:

```bash
python -m pytest -q
```

The suite covers retrieval, ranking metrics, vector storage, user interactions and API contracts. See the [Implementation Guide](IMPLEMENTATION_GUIDE.md) for local setup, dataset evaluation and optional re-ranker training.

## Project Structure

```text
SemanticSearch/
├── src/semantic_search/
│   ├── api.py                 # REST API and lifecycle
│   ├── bm25.py                # Keyword retrieval
│   ├── embeddings.py          # Text embeddings
│   ├── hybrid_retriever.py    # Search fusion
│   ├── vector_store.py        # Vector storage
│   ├── personalization.py    # User history and ranking
│   ├── reranker.py            # Optional ML re-ranking
│   └── metrics.py             # Evaluation metrics
├── data/                      # Demo corpus
├── eval/                      # Benchmark scripts
├── scripts/                   # Data generation and training
├── tests/                     # Automated tests
├── models/                    # Optional trained artifacts
├── Dockerfile
└── docker-compose.yml
```

## Future Improvements

- Authentication and authorization for user-specific endpoints.
- Scalable recommendation retrieval using vector indexes and incremental indexing.
- Recency-aware user preferences and richer interaction signals.

This backend is designed for local demonstration. Do not expose it publicly with its development credentials or store sensitive user data in it.

---

**Project extensions:** Persistent user interactions, personalized ranking, external benchmark runners and API containerization. Built on the open-source [semantic-search-recommendation-engine](https://github.com/sepfazeli/semantic-search-recommendation-engine). Original copyright and permissions are retained in [LICENSE](LICENSE).
