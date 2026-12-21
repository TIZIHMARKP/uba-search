import pickle
from pathlib import Path
from textproc import process

HERE = Path(__file__).resolve().parent


def doc_text(doc):
    return doc.get("T", "") + " " + doc.get("W", "")


def build_index(docs, stop=True, stem=True):
    postings = {}
    doc_len = {}
    for doc in docs:
        tokens = process(doc_text(doc), stop=stop, stem=stem)
        doc_len[doc["id"]] = len(tokens)
        for position, term in enumerate(tokens):
            postings.setdefault(term, {}).setdefault(doc["id"], []).append(position)
    return {"postings": postings, "doc_len": doc_len, "N": len(docs)}


def save_index(index, path=HERE / "index.pkl"):
    with open(path, "wb") as f:
        pickle.dump(index, f)


def load_index(path=HERE / "index.pkl"):
    with open(path, "rb") as f:
        return pickle.load(f)