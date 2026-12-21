import re
import time
from flask import Flask, request, render_template_string
from markupsafe import Markup, escape

from cranfield import load_documents
from index import build_index, save_index, load_index
from ranking import Ranker, rank
from boolean import boolean_search
from textproc import process, stem_word

app = Flask(__name__)

# ---------- load everything once, when the program starts ----------
DOCS = {d["id"]: d for d in load_documents()}
try:
    INDEX = load_index()
except FileNotFoundError:
    INDEX = build_index(list(DOCS.values()))
    save_index(INDEX)
RANKER = Ranker(INDEX)

WORD = re.compile(r"[A-Za-z0-9]+")

EXAMPLES = [
    ("boundary layer heat conduction", "bm25"),
    ("supersonic wing flutter", "bm25"),
    ("wing AND slipstream", "boolean"),
    ('"boundary layer" AND NOT "flat plate"', "boolean"),
]


def highlight(text, terms):
    """Wrap every word whose stem matches a query term in <mark>."""
    out = []
    for part in re.split(r"([A-Za-z0-9]+)", text):
        if part and WORD.fullmatch(part) and stem_word(part.lower()) in terms:
            out.append(f"<mark>{escape(part)}</mark>")
        else:
            out.append(str(escape(part)))
    return Markup("".join(out))


def make_snippet(doc, terms, length=260):
    text = doc.get("W", "")
    if not text:
        return ""
    start = 0
    for m in WORD.finditer(text):
        if stem_word(m.group(0).lower()) in terms:
            start = max(0, m.start() - 70)
            break
    if start > 0:
        start = text.find(" ", start) + 1 or start
    piece = text[start:start + length]
    if start + length < len(text):
        piece = piece.rsplit(" ", 1)[0] + " ..."
    if start > 0:
        piece = "... " + piece
    return highlight(piece, terms)


def make_title(doc):
    title = doc.get("T", "(no title)").rstrip(" .")
    return title[:1].upper() + title[1:]


def search(query, mode):
    """Return (list of document numbers, message)."""
    if mode == "bm25":
        return rank(RANKER.bm25(query), 10), ""
    if mode == "tfidf":
        return rank(RANKER.tfidf(query), 10), ""
    found = boolean_search(INDEX, query)
    return found[:10], f"{len(found)} documents match. Boolean search does not rank them, so the first 10 by document number are shown."


PAGE = """
<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>UBaSearch</title>
<style>
  :root {
    --ink: #14181f;
    --paper: #f6f4ef;
    --line: #d8d3c8;
    --accent: #9b2226;
    --muted: #6b6659;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    background: var(--paper);
    color: var(--ink);
    font-family: "Iowan Old Style", "Palatino Linotype", Palatino, Georgia, serif;
    line-height: 1.55;
  }

  /* ---------- masthead ---------- */
  .masthead {
    background: var(--ink);
    color: var(--paper);
    border-bottom: 4px solid var(--accent);
  }
  .masthead-inner {
    max-width: 860px;
    margin: 0 auto;
    padding: 20px 20px 18px;
    display: flex;
    align-items: baseline;
    justify-content: space-between;
    gap: 16px;
    flex-wrap: wrap;
  }
  .brand {
    font-size: 26px;
    letter-spacing: 1.5px;
    text-transform: uppercase;
    font-weight: normal;
    margin: 0;
  }
  .brand b {
    color: var(--accent);
    font-weight: normal;
  }
  .tagline {
    font-size: 13px;
    color: #b9b4a6;
    margin: 2px 0 0;
    font-style: italic;
  }
  .collection {
    font-size: 12px;
    letter-spacing: 1px;
    text-transform: uppercase;
    color: #b9b4a6;
    border-left: 1px solid #3a3f47;
    padding-left: 16px;
  }

  /* ---------- layout ---------- */
  .wrap {
    max-width: 860px;
    margin: 0 auto;
    padding: 26px 20px 60px;
  }

  /* ---------- search panel ---------- */
  .search-panel {
    background: #ffffff;
    border: 1px solid var(--line);
    border-top: 3px solid var(--accent);
    padding: 18px 18px 16px;
  }
  .search-row {
    display: flex;
    gap: 8px;
  }
  .search-row input[type=text] {
    flex: 1;
    padding: 11px 13px;
    font-size: 16px;
    font-family: inherit;
    color: var(--ink);
    background: var(--paper);
    border: 1px solid var(--line);
    border-radius: 2px;
  }
  .search-row input[type=text]:focus {
    outline: none;
    border-color: var(--accent);
    background: #ffffff;
  }
  .search-row button {
    padding: 11px 26px;
    font-size: 15px;
    font-family: inherit;
    letter-spacing: 0.5px;
    background: var(--ink);
    color: var(--paper);
    border: 1px solid var(--ink);
    border-radius: 2px;
    cursor: pointer;
  }
  .search-row button:hover {
    background: var(--accent);
    border-color: var(--accent);
  }

  .methods {
    margin-top: 14px;
    padding-top: 12px;
    border-top: 1px dashed var(--line);
    font-size: 14px;
    color: var(--muted);
    display: flex;
    align-items: center;
    flex-wrap: wrap;
    gap: 4px 18px;
  }
  .methods .label {
    text-transform: uppercase;
    letter-spacing: 1px;
    font-size: 11px;
    color: var(--muted);
  }
  .methods label {
    cursor: pointer;
    color: var(--ink);
  }
  .methods input {
    accent-color: var(--accent);
    margin-right: 4px;
    vertical-align: -1px;
  }

  .examples {
    margin-top: 12px;
    font-size: 13px;
    color: var(--muted);
  }
  .examples a {
    color: var(--accent);
    text-decoration: none;
    border-bottom: 1px dotted var(--accent);
    margin-right: 12px;
  }
  .examples a:hover {
    border-bottom-style: solid;
  }

  .hint {
    margin-top: 10px;
    font-size: 13px;
    color: var(--muted);
    font-style: italic;
    # border-left: 3px solid var(--line);
    padding-left: 10px;
  }

  /* ---------- notices ---------- */
  .message {
    margin-top: 18px;
    padding: 10px 14px;
    background: #fbf6e4;
    border: 1px solid #e0d5a8;
    # border-left: 4px solid var(--accent);
    font-size: 14px;
  }
  .error {
    margin-top: 18px;
    padding: 10px 14px;
    background: #fbeeee;
    border: 1px solid #e3bcbc;
    border-left: 4px solid var(--accent);
    font-size: 14px;
  }

  /* ---------- results ---------- */
  .status {
    margin: 22px 0 0;
    padding-bottom: 8px;
    border-bottom: 2px solid var(--ink);
    font-size: 12px;
    text-transform: uppercase;
    letter-spacing: 1.2px;
    color: var(--muted);
  }
  .status strong { color: var(--ink); }

  ol.results {
    list-style: none;
    margin: 0;
    padding: 0;
  }
  ol.results li {
    padding: 18px 0 18px 48px;
    border-bottom: 1px solid var(--line);
    position: relative;
  }
  ol.results li .num {
    position: absolute;
    left: 0;
    top: 20px;
    font-size: 13px;
    color: var(--muted);
    width: 34px;
    text-align: right;
  }
  .title {
    font-size: 18px;
    color: var(--ink);
    margin: 0 0 3px;
    line-height: 1.3;
  }
  .meta {
    font-size: 11px;
    text-transform: uppercase;
    letter-spacing: 1px;
    color: var(--accent);
  }
  .snippet {
    font-size: 14px;
    color: #33383f;
    margin-top: 7px;
  }
  mark {
    background: #f3e3a3;
    color: var(--ink);
    padding: 0 2px;
  }

  .empty {
    margin-top: 22px;
    padding: 30px 18px;
    border: 1px dashed var(--line);
    text-align: center;
    color: var(--muted);
    font-size: 15px;
    font-style: italic;
  }

  /* ---------- footer ---------- */
  footer {
    margin-top: 44px;
    padding-top: 14px;
    border-top: 1px solid var(--line);
    font-size: 12px;
    color: var(--muted);
    display: flex;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 6px;
  }
  footer .rule { color: var(--accent); }
</style>
</head>
<body>

<div class="masthead">
  <div class="masthead-inner">
    <div>
      <h1 class="brand">UBa<b>Search</b></h1>
      <p class="tagline">A small retrieval engine over the Cranfield aeronautics abstracts</p>
    </div>
    <div class="collection">1,400 documents</div>
  </div>
</div>

<div class="wrap">

  <div class="search-panel">
    <form method="get" action="/">
      <div class="search-row">
        <input type="text" name="q" value="{{ q }}" placeholder="Search the collection" autofocus>
        <button type="submit">Search</button>
      </div>
      <div class="methods">
        <span class="label">Ranking</span>
        <label><input type="radio" name="mode" value="bm25" {{ 'checked' if mode == 'bm25' }}>BM25</label>
        <label><input type="radio" name="mode" value="tfidf" {{ 'checked' if mode == 'tfidf' }}>tf-idf</label>
        <label><input type="radio" name="mode" value="boolean" {{ 'checked' if mode == 'boolean' }}>Boolean / phrase</label>
      </div>
    </form>
    <div class="examples">
      Try:
      {% for text, m in examples %}
        <a href="/?q={{ text|urlencode }}&mode={{ m }}">{{ text }}</a>
      {% endfor %}
    </div>
    {% if mode == 'boolean' %}
    <div class="hint">Boolean mode accepts AND, OR, NOT (in capitals), parentheses, and quoted phrases.</div>
    {% endif %}
  </div>

  {% if error %}
    <div class="error">{{ error }}</div>
  {% endif %}

  {% if searched and not error %}
    {% if message %}<div class="message">{{ message }}</div>{% endif %}
    <div class="status">Showing <strong>{{ results|length }}</strong> result(s) &middot; {{ seconds }} seconds</div>

    {% if results %}
      <ol class="results">
        {% for r in results %}
        <li>
          <div class="num">{{ loop.index }}</div>
          <div class="title">{{ r.title }}</div>
          <div class="meta">Document {{ r.id }}</div>
          <div class="snippet">{{ r.snippet }}</div>
        </li>
        {% endfor %}
      </ol>
    {% else %}
      <div class="empty">No document matches this query.</div>
    {% endif %}
  {% endif %}

  <footer>
    <span>UBaSearch <span class="rule">&mdash;</span> Information Retrieval project</span>
    <span>NAHPI, The University of Bamenda</span>
  </footer>

</div>
</body>
</html>
"""


@app.route("/")
def home():
    q = request.args.get("q", "").strip()
    mode = request.args.get("mode", "bm25")
    results, message, error, seconds = [], "", "", 0
    searched = bool(q)
    if searched:
        start = time.time()
        try:
            doc_ids, message = search(q, mode)
            terms = set(process(q))
            results = [
                {"id": d, "title": make_title(DOCS[d]), "snippet": make_snippet(DOCS[d], terms)}
                for d in doc_ids
            ]
        except Exception as exc:
            error = f"This query could not be understood: {exc}"
        seconds = round(time.time() - start, 3)
    return render_template_string(
        PAGE, q=q, mode=mode, results=results, message=message,
        error=error, searched=searched, seconds=seconds, examples=EXAMPLES,
    )


if __name__ == "__main__":
    print("Open http://127.0.0.1:5000 in your browser. Press Ctrl+C here to stop.")
    app.run(debug=False)