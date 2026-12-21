import re
from pathlib import Path
from nltk.stem import PorterStemmer

HERE = Path(__file__).resolve().parent
STOP = set((HERE / "data" / "english_stopwords.txt").read_text(encoding="utf-8").split())

_stemmer = PorterStemmer()
_cache = {}

def stem_word(word):
    if word not in _cache:
        _cache[word] = _stemmer.stem(word)
    return _cache[word]

def process(text, stop=True, stem=True):
    tokens = re.findall(r"[a-z0-9]+", text.lower())
    if stop:
        tokens = [t for t in tokens if t not in STOP]
    if stem:
        tokens = [stem_word(t) for t in tokens]
    return tokens