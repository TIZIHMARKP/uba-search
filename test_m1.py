from cranfield import load_documents, load_queries
from textproc import process

docs = load_documents()
queries = load_queries()

def text(d):
    return d.get("T", "") + " " + d.get("W", "")

print(process(text(docs[0]))[:7])
print(" ".join(process(queries[0]["W"])))
print(sum(len(process(text(d), stop=False, stem=False)) for d in docs))
print(sum(len(process(text(d), stem=False)) for d in docs))