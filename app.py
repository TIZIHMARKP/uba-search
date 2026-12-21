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
  :root { --navy:#13294b; --blue:#2f6fed; --soft:#eef3ff; --text:#1d2433; --muted:#6b7385; }
  * { box-sizing: border-box; }
  body { margin:0; font-family: "Segoe UI", Arial, sans-serif; background:#f4f6fb; color:var(--text); }
  header { background: linear-gradient(135deg, #13294b, #2f6fed); color:#fff; padding:34px 16px 70px; text-align:center; }
  header h1 { margin:0; font-size:34px; letter-spacing:.5px; }
  header p { margin:6px 0 0; opacity:.85; }
  main { max-width:780px; margin:-44px auto 40px; padding:0 16px; }
  .card { background:#fff; border-radius:14px; box-shadow:0 6px 22px rgba(19,41,75,.10); padding:20px; }
  .searchbox { display:flex; gap:10px; }
  .searchbox input[type=text] { flex:1; padding:14px 16px; font-size:17px; border:2px solid #dde3f0; border-radius:10px; outline:none; }
  .searchbox input[type=text]:focus { border-color:var(--blue); }
  .searchbox button { background:var(--blue); color:#fff; border:0; border-radius:10px; padding:0 26px; font-size:16px; font-weight:600; cursor:pointer; }
  .searchbox button:hover { background:#1f5ad1; }
  .modes { display:flex; gap:8px; margin-top:14px; flex-wrap:wrap; align-items:center; }
  .modes .label { color:var(--muted); font-size:14px; margin-right:4px; }
  .modes input { display:none; }
  .modes span { display:inline-block; padding:7px 15px; border-radius:20px; background:var(--soft); color:var(--navy); font-size:14px; cursor:pointer; border:1px solid transparent; }
  .modes input:checked + span { background:var(--navy); color:#fff; }
  .chips { margin-top:14px; font-size:13px; color:var(--muted); }
  .chips a { display:inline-block; margin:4px 6px 0 0; padding:4px 11px; border:1px solid #d5dcec; border-radius:16px; color:var(--navy); text-decoration:none; background:#fff; }
  .chips a:hover { background:var(--soft); }
  .hint { margin-top:12px; font-size:13px; color:var(--muted); }
  .note { margin:18px 0 6px; padding:10px 14px; background:#fff8e6; border-left:4px solid #f0b429; border-radius:6px; font-size:14px; }
  .error { margin:18px 0 6px; padding:10px 14px; background:#fdecec; border-left:4px solid #d64545; border-radius:6px; font-size:14px; }
  .stats { margin:20px 2px 8px; color:var(--muted); font-size:14px; }
  .result { display:flex; gap:14px; background:#fff; border-radius:12px; padding:16px; margin-bottom:12px; box-shadow:0 2px 10px rgba(19,41,75,.06); }
  .rank { flex:0 0 36px; height:36px; border-radius:50%; background:var(--soft); color:var(--blue); font-weight:700; display:flex; align-items:center; justify-content:center; }
  .title { font-size:18px; font-weight:600; color:var(--navy); }
  .tag { display:inline-block; margin-top:4px; font-size:12px; color:var(--muted); background:#f0f2f7; padding:2px 8px; border-radius:10px; }
  .snippet { margin-top:8px; line-height:1.55; color:#39425a; font-size:15px; }
  mark { background:#ffe58f; padding:0 2px; border-radius:3px; }
  .empty { text-align:center; color:var(--muted); padding:30px 0; }
  footer { text-align:center; color:var(--muted); font-size:13px; padding-bottom:30px; }
</style>
</head>
<body>
<header>
  <h1>UBaSearch</h1>
  <p>A mini search engine for the Cranfield collection &middot; 1,400 aeronautics abstracts</p>
</header>

<main>
  <div class="card">
    <form method="get" action="/">
      <div class="searchbox">
        <input type="text" name="q" value="{{ q }}" placeholder="Type your query here..." autofocus>
        <button type="submit">Search</button>
      </div>
      <div class="modes">
        <span class="label">Method:</span>
        <label><input type="radio" name="mode" value="bm25" {{ 'checked' if mode == 'bm25' }}><span>BM25</span></label>
        <label><input type="radio" name="mode" value="tfidf" {{ 'checked' if mode == 'tfidf' }}><span>tf-idf</span></label>
        <label><input type="radio" name="mode" value="boolean" {{ 'checked' if mode == 'boolean' }}><span>Boolean / phrase</span></label>
      </div>
    </form>
    <div class="chips">Try:
      {% for text, m in examples %}
        <a href="/?q={{ text|urlencode }}&mode={{ m }}">{{ text }}</a>
      {% endfor %}
    </div>
    {% if mode == 'boolean' %}
    <div class="hint">Use AND, OR, NOT in capital letters, brackets, and quotes for exact phrases.</div>
    {% endif %}
  </div>

  {% if error %}
    <div class="error">{{ error }}</div>
  {% endif %}

  {% if searched and not error %}
    {% if message %}<div class="note">{{ message }}</div>{% endif %}
    <div class="stats">Showing {{ results|length }} result(s) &middot; {{ seconds }} seconds</div>
    {% for r in results %}
      <div class="result">
        <div class="rank">{{ loop.index }}</div>
        <div>
          <div class="title">{{ r.title }}</div>
          <span class="tag">Document {{ r.id }}</span>
          <div class="snippet">{{ r.snippet }}</div>
        </div>
      </div>
    {% else %}
      <div class="empty">No document matches this query.</div>
    {% endfor %}
  {% endif %}
</main>

<footer>UBaSearch &middot; Information Retrieval project &middot; NAHPI, The University of Bamenda</footer>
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