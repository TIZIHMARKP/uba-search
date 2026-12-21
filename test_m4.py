from cranfield import (load_queries, parse_qrels, relevant_set,
                       precision_at_k, average_precision, ndcg_at_k)
from index import load_index
from ranking import Ranker, rank

queries = load_queries()
qrels = parse_qrels()
ranker = Ranker(load_index())

print("Top 5 documents for query 1 (BM25):", rank(ranker.bm25(queries[0]["W"]), 5))
print("Top 5 documents for query 1 (tf-idf):", rank(ranker.tfidf(queries[0]["W"]), 5))
print()

for name, scorer in [("tf-idf", ranker.tfidf), ("BM25", ranker.bm25)]:
    p10s, aps, ndcgs = [], [], []
    for q in queries:
        judgments = qrels[q["qid"]]
        ranking = rank(scorer(q["W"]))
        p10s.append(precision_at_k(ranking, relevant_set(judgments), 10))
        aps.append(average_precision(ranking, relevant_set(judgments)))
        ndcgs.append(ndcg_at_k(ranking, judgments, 10))
    n = len(queries)
    print(f"{name:7} P@10 {sum(p10s)/n:.4f}  MAP {sum(aps)/n:.4f}  nDCG@10 {sum(ndcgs)/n:.4f}")