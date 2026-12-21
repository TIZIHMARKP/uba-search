from cranfield import (load_documents, load_queries, parse_qrels, relevant_set,
                       precision_at_k, average_precision, ndcg_at_k)
from index import build_index
from ranking import Ranker, rank


def evaluate(scorer, queries, qrels):
    p10s, aps, ndcgs = [], [], []
    for q in queries:
        judgments = qrels[q["qid"]]
        relevant = relevant_set(judgments)
        ranking = rank(scorer(q["W"]))
        p10s.append(precision_at_k(ranking, relevant, 10))
        aps.append(average_precision(ranking, relevant))
        ndcgs.append(ndcg_at_k(ranking, judgments, 10))
    n = len(queries)
    return sum(p10s) / n, sum(aps) / n, sum(ndcgs) / n


def run_all():
    docs = load_documents()
    queries = load_queries()
    qrels = parse_qrels()
    configs = [
        ("no stop words, no stemming", False, False),
        ("stop words removed, no stemming", True, False),
        ("stop words removed + stemming", True, True),
    ]
    rows = []
    for label, stop, stem in configs:
        ranker = Ranker(build_index(docs, stop=stop, stem=stem), stop=stop, stem=stem)
        for model, scorer in [("tf-idf", ranker.tfidf), ("BM25", ranker.bm25)]:
            rows.append((model, label) + evaluate(scorer, queries, qrels))
    return rows


if __name__ == "__main__":
    rows = run_all()
    lines = [f"{'Model':8}{'Configuration':34}{'P@10':>8}{'MAP':>8}{'nDCG@10':>10}"]
    for model, label, p10, ap, ndcg in rows:
        lines.append(f"{model:8}{label:34}{p10:8.4f}{ap:8.4f}{ndcg:10.4f}")
    text = "\n".join(lines)
    print(text)
    with open("results.txt", "w", encoding="utf-8") as f:
        f.write(text + "\n")