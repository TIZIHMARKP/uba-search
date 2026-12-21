# UBaSearch — Mini Search Engine for the Cranfield Collection

A small information retrieval system built for the Cranfield collection (1,400 aeronautics abstracts and 225 queries). It reads the documents, cleans the text, builds an inverted index with word positions, answers Boolean and phrase queries, ranks results with tf-idf and BM25, and serves everything through a simple Flask web page

This is our Group 3 project for Information Retrieval at NAHPI, The University of Bamenda (2026/2027)

---

## What the system can do

- **Text processing**: lowercases text, removes stop words from the provided list, and applies Porter stemming with a cache so a word is never stemmed twice
- **Indexing**: builds and saves an inverted index that stores the documents and exact word positions for every term, plus document lengths for BM25
- **Boolean and phrase search**: supports `AND`, `OR`, `NOT` (in capitals), brackets, and quoted phrases checked against stored positions
- **Ranked retrieval**: our own tf-idf with cosine similarity and our own BM25 (k1 = 1.5, b = 0.75), written without using a ranking library
- **Evaluation**: runs all 225 queries and reports P@10, MAP, and nDCG@10 across text-processing configurations
- **Web interface**: a search box with a method selector, clickable example queries, ranked results, highlighted snippets, and clear error messages

---

## Getting started

Install the dependencies once:

```bash
python -m pip install nltk flask rank_bm25
```

Make sure `cran.all.1400`, `cran.qry`, `cranqrel`, and `english_stopwords.txt` are inside the `data` folder.

Build the index first (this creates `index.pkl`):

```bash
python test_m2.py
```

Start the web page:

```bash
python app.py
```

Then open `http://127.0.0.1:5000` in a browser

To repeat the full evaluation and write `results.txt`:

```bash
python evaluate.py
```

---

## Using the web page

Type a query, pick **BM25**, **tf-idf**, or **Boolean / phrase**, and press Search. Results show the rank, document title, document number, and an abstract snippet starting near the first matching word, with matching terms highlighted

In Boolean mode, the page reports how many documents matched in total. Since Boolean search does not rank documents, it shows the first 10 by document number and says so. Malformed queries show a message instead of crashing the page

### Screenshots

![UBaSearch main interface](screenshots/2_1-mainUI.png)

![UBaSearch results view](screenshots/2_2-mainUI.png)

---

## Evaluation summary

All 225 queries were run against the relevance judgments (codes 1–4 treated as relevant, code -1 ignored; graded gains used for nDCG@10)

| Model | Configuration | P@10 | MAP | nDCG@10 |
|---|---|---|---|---|
| tf-idf | no stop words, no stemming | 0.1996 | 0.2477 | 0.3027 |
| BM25 | no stop words, no stemming | 0.2298 | 0.2819 | 0.3489 |
| tf-idf | stop words removed, no stemming | 0.2044 | 0.2536 | 0.3096 |
| BM25 | stop words removed, no stemming | 0.2378 | 0.2958 | 0.3655 |
| tf-idf | stop words removed and stemming | 0.2209 | 0.2761 | 0.3369 |
| BM25 | stop words removed and stemming | **0.2436** | **0.3195** | **0.3802** |

For comparison, the `rank_bm25` library baseline (no processing) gave P@10 0.2200, MAP 0.2689, nDCG@10 0.3373

What we took away from this:

- BM25 beat tf-idf in every configuration and on all three measures.
- Each text-processing step helped. Stemming gave the larger gain because the collection writes the same idea in several forms (for example, *investigate*, *investigated*, *investigation*).
- Our BM25 without processing (MAP 0.2819) sits close to the library baseline (0.2689); the small gap comes from a slightly different idf formula

---

## A few notes and limits

- Only one collection was used and no significance tests were run, so small differences should be read with care
- The choice of which relevance codes count as relevant changes the numbers
- BM25 parameters were left at the usual values and were not tuned
- In Boolean mode, operators must be in capitals, and a standalone stop word matches nothing. Since stop words are removed from phrases, a phrase is matched on its remaining words
- The interface is intentionally a thin layer over the search code. It adds no search logic of its own

---

## Deliverables in this project

- `app.py` — Flask web interface
- `cranfield.py`, `textproc.py`, `index.py`, `boolean.py`, `ranking.py` — the search engine modules
- `evaluation.py` — P@10, MAP, and nDCG@10 evaluation
- `test_m1.py - test_m4.py` — builds and checks `index.pkl`
- `report/UBaSearch_Report.pdf` — the full project report
- `results.txt` — evaluation output