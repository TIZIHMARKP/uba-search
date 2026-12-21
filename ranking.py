import math
from collections import Counter, defaultdict
from textproc import process


class Ranker:
    def __init__(self, index, stop=True, stem=True):
        self.postings = index["postings"]
        self.doc_len = index["doc_len"]
        self.N = index["N"]
        self.avgdl = sum(self.doc_len.values()) / self.N
        self.stop = stop
        self.stem = stem
        self.norms = self._doc_norms()

    def query_terms(self, text):
        return process(text, stop=self.stop, stem=self.stem)

    # ---------- tf-idf with cosine similarity ----------
    def _doc_norms(self):
        squares = defaultdict(float)
        for term, plist in self.postings.items():
            idf = math.log10(self.N / len(plist))
            for doc_id, positions in plist.items():
                w = (1 + math.log10(len(positions))) * idf
                squares[doc_id] += w * w
        return {d: math.sqrt(v) for d, v in squares.items()}

    def tfidf(self, text):
        q_tf = Counter(self.query_terms(text))
        q_weights = {}
        for term, tf in q_tf.items():
            if term in self.postings:
                idf = math.log10(self.N / len(self.postings[term]))
                q_weights[term] = (1 + math.log10(tf)) * idf
        q_norm = math.sqrt(sum(w * w for w in q_weights.values()))
        scores = defaultdict(float)
        for term, wq in q_weights.items():
            idf = math.log10(self.N / len(self.postings[term]))
            for doc_id, positions in self.postings[term].items():
                wd = (1 + math.log10(len(positions))) * idf
                scores[doc_id] += wq * wd
        if q_norm == 0:
            return {}
        return {d: s / (self.norms[d] * q_norm) for d, s in scores.items() if self.norms[d] > 0}

    # ---------- BM25 ----------
    def bm25(self, text, k1=1.5, b=0.75):
        scores = defaultdict(float)
        for term in self.query_terms(text):
            plist = self.postings.get(term)
            if not plist:
                continue
            df = len(plist)
            idf = math.log(1 + (self.N - df + 0.5) / (df + 0.5))
            for doc_id, positions in plist.items():
                tf = len(positions)
                norm = k1 * (1 - b + b * self.doc_len[doc_id] / self.avgdl)
                scores[doc_id] += idf * tf * (k1 + 1) / (tf + norm)
        return scores


def rank(scores, k=None):
    ordered = sorted(scores, key=lambda d: (-scores[d], d))
    return ordered[:k] if k else ordered