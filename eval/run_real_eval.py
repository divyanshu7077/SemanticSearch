#!/usr/bin/env python
"""Run actual external-data benchmarks; datasets must be downloaded separately."""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from semantic_search.corpus import Document
from semantic_search.embeddings import Embedder
from semantic_search.metrics import ndcg_at_k, recall_at_k
from semantic_search.personalization import PersonalRecommender


def summarize(rows, k):
    if not rows:
        raise ValueError('No eligible evaluation examples')
    return {f'recall@{k}': sum(recall_at_k(r, set(q), k) for r, q in rows) / len(rows),
            f'ndcg@{k}': sum(ndcg_at_k(r, q, k) for r, q in rows) / len(rows)}


def movielens(path, embedder, k):
    genres = 'unknown|Action|Adventure|Animation|Children|Comedy|Crime|Documentary|Drama|Fantasy|Film-Noir|Horror|Musical|Mystery|Romance|Sci-Fi|Thriller|War|Western'.split('|')
    items = {}
    with (path / 'u.item').open(encoding='latin-1') as f:
        for row in csv.reader(f, delimiter='|'):
            items[row[0]] = row[1] + '. Genres: ' + ', '.join(g for g, flag in zip(genres, row[5:]) if flag == '1')
    events = []
    with (path / 'u.data').open() as f:
        for u, item, rating, ts in csv.reader(f, delimiter='\t'):
            if item in items:
                events.append((int(ts), u, item, int(rating)))
    events.sort()
    cutoff = events[int(len(events) * .8)][0]
    train, test, seen = defaultdict(list), defaultdict(set), defaultdict(set)
    popularity = Counter()
    for ts, user, item, rating in events:
        if ts < cutoff:
            seen[user].add(item)
            if rating >= 4:
                action = 'bookmark' if rating == 5 else 'like'
                train[user].append((item, action))
                popularity[item] += 4 if rating == 5 else 3
        elif rating >= 4:
            test[user].add(item)
    ids = list(items)
    engine = PersonalRecommender(ids, embedder.encode(list(items.values()), show_progress_bar=True))
    catalog = set(ids)
    pop_order = sorted(ids, key=lambda d: (-popularity[d], d))
    baseline, personalized = [], []
    for user, targets in test.items():
        targets = targets - seen[user]
        if not train[user] or not targets:
            continue
        allowed = catalog - seen[user]
        relevance = dict.fromkeys(targets, 1)
        _, ranked = engine.recommend(train[user], popularity, k, allowed)
        personalized.append(([d for d, _ in ranked], relevance))
        baseline.append(([d for d in pop_order if d in allowed][:k], relevance))
    return {'dataset': 'MovieLens 100K', 'catalog_size': len(ids), 'eligible_users': len(personalized),
            'global_timestamp_cutoff': cutoff, 'positive_rating_threshold': 4,
            'popularity': summarize(baseline, k), 'personalized': summarize(personalized, k)}


def scifact(path, embedder, k):
    from semantic_search.bm25 import BM25Index
    from semantic_search.hybrid_retriever import HybridRetriever
    from semantic_search.vector_store import SQLiteVectorStore
    def load(name):
        return [json.loads(line) for line in (path / name).read_text(encoding='utf-8').splitlines() if line.strip()]
    docs = [Document(str(r['_id']), 'science', 'research', r.get('title', ''), r['text']) for r in load('corpus.jsonl')]
    queries = {str(r['_id']): r['text'] for r in load('queries.jsonl')}
    qrels = defaultdict(dict)
    with (path / 'qrels' / 'test.tsv').open() as f:
        for row in csv.DictReader(f, delimiter='\t'):
            if int(row['score']) > 0:
                qrels[row['query-id']][row['corpus-id']] = int(row['score'])
    bm25 = BM25Index(docs)
    store = SQLiteVectorStore(':memory:')
    store.upsert([d.id for d in docs], embedder.encode([d.full_text for d in docs], show_progress_bar=True))
    retriever = HybridRetriever(docs, bm25, store, embedder)
    runs = defaultdict(list)
    pool = max(50, k)
    for qid, relevance in qrels.items():
        q = queries[qid]
        runs['bm25'].append(([r.doc_id for r in bm25.search(q, k)], relevance))
        runs['vector'].append(([d for d, _ in store.search(embedder.encode([q])[0], k)], relevance))
        runs['hybrid_rrf'].append(([r.doc_id for r in retriever.search(q, top_k=k, candidate_pool=pool, method='rrf')], relevance))
    store.close()
    return {'dataset': 'BEIR SciFact test', 'catalog_size': len(docs), 'queries': len(qrels),
            **{name: summarize(rows, k) for name, rows in runs.items()}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset', choices=['movielens', 'scifact'])
    parser.add_argument('directory', type=Path)
    parser.add_argument('--k', type=int, default=10)
    parser.add_argument('--allow-fallback', action='store_true', help='Allow lexical hashed embeddings for smoke tests only')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.k < 1:
        parser.error('--k must be positive')
    embedder = Embedder()
    if embedder.using_fallback and not args.allow_fallback:
        parser.error('Sentence Transformer unavailable; use --allow-fallback only for a smoke test')
    result = {'embedding_backend': 'hashed-bow (not semantic)' if embedder.using_fallback else embedder.model_name,
              **(movielens if args.dataset == 'movielens' else scifact)(args.directory, embedder, args.k)}
    output = json.dumps(result, indent=2)
    print(output)
    if args.output:
        args.output.write_text(output + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
