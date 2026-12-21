"""UBaSearch starter: from the Cranfield files to P@10, MAP and nDCG@10.

Information Retrieval, Tangu Achilis Shey Dor, NAHPI 2026/2027.

This is the walkthrough from the project brief, wired to the real collection
instead of the three sample strings. Keep this file in the same folder as
cran.all.1400, cran.qry and cranqrel, then run:

    python starter.py

What it gives you: a tested reader for the three Cranfield files, the three
evaluation measures the project asks for (P@10, MAP, nDCG@10), and one
baseline run with the rank_bm25 library so you have numbers to aim at.

What it does NOT give you, because it is the project: your own inverted index
(M2), your own Boolean and phrase queries (M3), your own tf-idf and BM25
(M4), and your improvement (M6). The library below is a yardstick for
checking your own BM25, never a submission.
"""

import math
import re
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent / "data"


# ---- Step 1: Reading the Cranfield files ----
#
# cran.all.1400  one record per document: .I <number>, then .T title,
#                .A authors, .B source, .W abstract.
# cran.qry       one record per query: .I <number> and .W text only.
# cranqrel       one judgment per line: query number, document number,
#                relevance code.

def parse_cranfield(text):
    """Split a .I/.T/.A/.B/.W file into a list of records."""
    records = []
    for block in re.split(r"^\.I ", text, flags=re.M)[1:]:
        lines = block.split("\n")
        record, field = {"id": int(lines[0])}, None
        for line in lines[1:]:
            if re.match(r"^\.[TABW]$", line.strip()):
                field = line.strip()[1]               # T, A, B or W
                record[field] = ""
            elif field:
                record[field] += line.strip() + " "
        for f in "TABW":
            if f in record:
                record[f] = record[f].strip()
        records.append(record)
    return records


def load_documents(path=HERE / "cran.all.1400"):
    return parse_cranfield(path.read_text(encoding="utf-8", errors="replace"))


def load_queries(path=HERE / "cran.qry"):
    """Read the queries and give each one the number cranqrel uses.

    Watch out. In cran.qry the .I numbers skip: 001, 002, 004, 008, ... up to
    365, for 225 queries. cranqrel numbers the same queries 1 to 225, in file
    order. If you join on the .I number your MAP will be close to zero and
    your code will look broken when only the numbering is wrong. So we keep
    the .I number as "id" and add the judgment number as "qid".
    """
    queries = parse_cranfield(path.read_text(encoding="utf-8", errors="replace"))
    for qid, query in enumerate(queries, start=1):
        query["qid"] = qid
    return queries


# ---- Step 2: Reading the relevance judgments ----
#
# Cleverdon's scale, as quoted in cranqrel.readme: 1 is a complete answer to
# the question, 2 highly relevant, 3 useful, 4 of minimum interest, 5 of no
# interest (never written in the file). SMALL CODE = MORE RELEVANT.
#
# The file also holds 225 lines with the code -1, exactly one per query. That
# code is not part of Cleverdon's scale and cranqrel.readme does not explain
# it, so we leave those lines out of the relevant set. Say so in your report.

RELEVANT_CODES = (1, 2, 3, 4)      # binary relevance for P@10 and MAP
# The brief's walkthrough used max_code=3, i.e. codes (1, 2, 3). Either is
# fine; the baseline gives P@10 0.2200 / MAP 0.2689 with (1, 2, 3, 4) and
# P@10 0.1840 / MAP 0.2568 with (1, 2, 3). See README.md, trap 4.
GAIN = {1: 4, 2: 3, 3: 2, 4: 1}    # graded gain for nDCG; -1 and anything else: 0


def parse_qrels(path=HERE / "cranqrel"):
    """Return {qid: {doc_id: code}} with the codes kept, not thrown away.

    nDCG needs the grades, so do not reduce the judgments to a set of
    document numbers while reading them. Reduce later, per measure.
    """
    qrels = defaultdict(dict)
    for line in path.read_text(encoding="utf-8").strip().split("\n"):
        parts = line.split()
        if len(parts) != 3:
            continue
        qid, doc_id, code = int(parts[0]), int(parts[1]), int(parts[2])
        qrels[qid][doc_id] = code
    return qrels


def relevant_set(judgments):
    """The document numbers counted as relevant: {doc_id: code} -> set."""
    return {d for d, code in judgments.items() if code in RELEVANT_CODES}


# ---- Step 3: The three measures ----

def precision_at_k(ranking, relevant, k=10):
    if k == 0:
        return 0.0
    hits = sum(1 for d in ranking[:k] if d in relevant)
    return hits / k


def average_precision(ranking, relevant):
    """Mean of the precisions at every rank that holds a relevant document."""
    if not relevant:
        return 0.0
    hits, total = 0, 0.0
    for rank, doc_id in enumerate(ranking, start=1):
        if doc_id in relevant:
            hits += 1
            total += hits / rank
    return total / len(relevant)


def dcg(gains):
    return sum(g / math.log2(rank + 1) for rank, g in enumerate(gains, start=1))


def ndcg_at_k(ranking, judgments, k=10):
    """Graded nDCG@k. judgments is {doc_id: code} for this query."""
    gains = [GAIN.get(judgments.get(d, 0), 0) for d in ranking[:k]]
    ideal = sorted((GAIN.get(c, 0) for c in judgments.values()), reverse=True)[:k]
    best = dcg(ideal)
    return dcg(gains) / best if best else 0.0


# ---- Step 4: One baseline run, to give you numbers to aim at ----

def tokenize(text):
    """Deliberately plain: no stop-word removal, no stemming. That is M1."""
    return re.findall(r"[a-z0-9]+", text.lower())


def main():
    docs = load_documents()
    queries = load_queries()
    qrels = parse_qrels()

    print(f"documents          {len(docs)}")
    print(f"queries            {len(queries)}")
    print(f"judged queries     {len(qrels)}")
    print(f"judgments          {sum(len(v) for v in qrels.values())}")
    print(f"doc 3 title        {docs[2]['T'][:60]}")
    print(f"query 1 (.I {queries[0]['id']:03d})    {queries[0]['W'][:60]}")
    print()

    try:
        from rank_bm25 import BM25Okapi
    except ImportError:
        print("rank_bm25 is not installed, so the baseline run is skipped.")
        print("Install it with:  pip install rank_bm25")
        return

    doc_ids = [d["id"] for d in docs]
    bm25 = BM25Okapi([tokenize(d.get("T", "") + " " + d.get("W", "")) for d in docs])

    p10s, aps, ndcgs = [], [], []
    for query in queries:
        judgments = qrels[query["qid"]]
        relevant = relevant_set(judgments)
        scores = bm25.get_scores(tokenize(query["W"]))
        order = sorted(range(len(docs)), key=lambda i: -scores[i])
        ranking = [doc_ids[i] for i in order]
        p10s.append(precision_at_k(ranking, relevant, 10))
        aps.append(average_precision(ranking, relevant))
        ndcgs.append(ndcg_at_k(ranking, judgments, 10))

    n = len(queries)
    print("baseline: rank_bm25 on title + abstract, no stop words, no stemming")
    print(f"P@10     {sum(p10s) / n:.4f}")
    print(f"MAP      {sum(aps) / n:.4f}")
    print(f"nDCG@10  {sum(ndcgs) / n:.4f}")
    print()
    print("Your own BM25 should land close to these. Far below means a bug;")
    print("far above usually means the query numbering or the judgments are")
    print("being read wrongly. Report your own numbers, not these.")


if __name__ == "__main__":
    main()
