# Personalized recommendation extension

## Run locally (Python 3.11 recommended)

```bash
python -m venv .venv
```

Activate: Windows PowerShell `.venv\Scripts\Activate.ps1`; macOS/Linux `source .venv/bin/activate`.

```bash
python -m pip install -r requirements.txt
python -m pip install -e .
uvicorn semantic_search.api:app --reload
```

Open http://localhost:8000/docs. By default, vectors are held in SQLite memory and interaction history persists in `data/users.db`. To use PostgreSQL for both vector storage and history, run `docker compose up --build` and open the same URL. First build/model download can be large. `GET /health` reports whether the real embedding model or hashed fallback is active. The bundled corpus is synthetic; external benchmarks are independent of the demo corpus.

## New APIs (existing /search and /recommend remain unchanged)

| Endpoint | Purpose |
|---|---|
| POST /users | Create an anonymous user profile; returns user_id |
| POST /interactions | Store a view, like or bookmark (204; duplicate action is idempotent) |
| GET /users/{user_id}/interactions | Read user's interaction history |
| GET /users/{user_id}/recommendations?top_k=10&domain=technology | Recommend unseen items, optionally filtered by domain |

Swagger demo: create two users, use `/search?q=cloud computing` and `/search?q=baking bread` to find document IDs, record a like for each user with different documents, then request each user's recommendations. A sample interaction body is `{"user_id":"<returned ID>","doc_id":"<search result ID>","action":"like"}`. Before adding an interaction the strategy is `popular`; after a valid interaction it is `personalized`. Compare results and verify already-seen items are excluded. Unknown users/documents return 404, invalid actions and invalid top_k return 422.

## What changed and why

- `personalization.py`: user and interaction tables, foreign key to users, composite primary key preventing duplicate actions, document popularity index, weighted profile and ranking. SQLite and PostgreSQL use parameterized SQL. Catalog IDs are validated by the API against the loaded corpus (no database document foreign key).
- `api.py`: initialize history store on startup, add new endpoints and response models; original document-to-document recommendation still works.
- `eval/run_real_eval.py`: real data evaluation, independent of the synthetic demo and original re-ranker.
- `tests/test_personalization.py`, `tests/test_api.py`: persistence, idempotency, preference weighting, isolation, cold start and validation.
- `Dockerfile`, `docker-compose.yml`: optional containerized API plus pgvector database.

## Algorithm

For each interacted document, use its existing 384-dimensional embedding. Views contribute weight 1, likes 3, bookmarks 4. Distinct action types on a document add together, while repeated identical actions do not inflate the profile. Compute the weighted centroid `p = sum(w_i * e_i) / sum(w_i)`, then rank candidate items by cosine similarity with p. Exclude every previously interacted item and apply optional domain filtering. Without a nonzero profile, rank by total interaction weights across users, breaking ties by ID. Popularity scores are counts/weights, not cosine similarity; the strategy field distinguishes them.

This is exact in-memory content-based ranking, not collaborative filtering and not ANN retrieval for recommendations. The original search API still uses its BM25 and pgvector hybrid retrieval when PostgreSQL is enabled. Exact ranking costs roughly O(Nd + N log N) for N documents and d embedding dimensions; for a larger system, use pgvector nearest-neighbor candidate retrieval with exclusions and filters, then rerank a smaller pool. The demo uses anonymous UUIDs but no authentication or authorization: do not expose it publicly with real user data. No dislike, deletion, time decay or multi-worker profile cache is implemented.

## Real-world benchmarks

Download [MovieLens 100K](https://grouplens.org/datasets/movielens/100k/) from GroupLens and extract `ml-100k` into `data/real_benchmarks/`. Respect its dataset-specific terms. Download [BEIR SciFact](https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip) and extract `scifact` into the same directory. Do not commit external datasets to GitHub. See [BEIR dataset information](https://github.com/beir-cellar/beir/wiki/Datasets-available).

```bash
python eval/run_real_eval.py movielens data/real_benchmarks/ml-100k --k 10 --output eval/real_results_movielens.json
python eval/run_real_eval.py scifact data/real_benchmarks/scifact --k 10 --output eval/real_results_scifact.json
```

MovieLens uses a global chronological cutoff at the 80th percentile of interaction timestamps, then builds user profiles and popularity counts only from earlier ratings. Ratings >=4 are positive signals, with 5 mapped to bookmarks and 4 to likes. All previously rated movies are excluded; evaluate only users with a positive training history and unseen positive test item. The fixed movie catalog uses titles and genres, not review text. Report eligible user count and compare personalized ranking with a train-only popularity baseline. It is an offline proxy for user preferences, not a live A/B test; unobserved items are treated as non-relevant and the fixed catalog may contain movies not previously rated before the cutoff.

SciFact evaluates the original BM25, dense cosine and RRF hybrid retrieval on the BEIR test relevance judgments, using the same corpus and no trained re-ranker. Both scripts report macro-average Recall@K and NDCG@K. Results are computed only on execution, never prefilled. Real model loading is required by default; `--allow-fallback` is intended for explicitly labeled smoke tests, not semantic quality claims.

## Tests

```bash
python -m pytest -q
```

During preparation, personalization and ranking-metric unit tests passed using installed NumPy and Pytest. The environment lacked rank-bm25, Sentence Transformers, PostgreSQL/pgvector and Docker; run the complete suite and both benchmark commands locally before claiming those results. Existing upstream synthetic results remain separate.

## Interview explanation

After you have run and understood the changes, explain: “I extended an existing hybrid search engine with persistent user interaction histories. I modeled user preferences as a weighted centroid of document embeddings and ranked unseen content by cosine similarity. I handled cold starts with popularity ranking, added request validation, and designed idempotent interaction writes using a composite primary key. I added external-data benchmark runners for MovieLens and SciFact and compared against baseline methods.” Only quote actual metrics you have measured. Keep upstream attribution and be clear about which code was extended versus inherited.
