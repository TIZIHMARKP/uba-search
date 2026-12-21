import os
from cranfield import load_documents
from index import build_index, save_index, load_index

docs = load_documents()
index = build_index(docs)
save_index(index)
index = load_index()

postings = index["postings"]
print("documents:", index["N"])
print("vocabulary size:", len(postings))
print("total postings (term, doc pairs):", sum(len(p) for p in postings.values()))
print("index file size (KB):", round(os.path.getsize("index.pkl") / 1024))
print("doc 1 positions of 'wing':", postings["wing"][1])
print("documents containing 'wing':", len(postings["wing"]))