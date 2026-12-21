import re
from textproc import process


def term_docs(index, word):
    tokens = process(word)
    if not tokens:
        return set()
    return set(index["postings"].get(tokens[0], {}))


def phrase_docs(index, phrase):
    terms = process(phrase)
    if not terms:
        return set()
    postings = index["postings"]
    if any(t not in postings for t in terms):
        return set()
    candidates = set(postings[terms[0]])
    for t in terms[1:]:
        candidates &= set(postings[t])
    result = set()
    for d in candidates:
        starts = postings[terms[0]][d]
        others = [set(postings[t][d]) for t in terms[1:]]
        for s in starts:
            if all(s + i + 1 in others[i] for i in range(len(others))):
                result.add(d)
                break
    return result


def split_query(query):
    return re.findall(r'"[^"]*"|\(|\)|[^\s()"]+', query)


class Parser:
    def __init__(self, index, query):
        self.index = index
        self.all_docs = set(index["doc_len"])
        self.tokens = split_query(query)
        self.pos = 0

    def peek(self):
        return self.tokens[self.pos] if self.pos < len(self.tokens) else None

    def next(self):
        token = self.peek()
        self.pos += 1
        return token

    def parse_or(self):
        result = self.parse_and()
        while self.peek() == "OR":
            self.next()
            result = result | self.parse_and()
        return result

    def parse_and(self):
        result = self.parse_not()
        while self.peek() == "AND":
            self.next()
            result = result & self.parse_not()
        return result

    def parse_not(self):
        if self.peek() == "NOT":
            self.next()
            return self.all_docs - self.parse_not()
        return self.parse_atom()

    def parse_atom(self):
        token = self.next()
        if token is None:
            raise ValueError("The query ended too early")
        if token == "(":
            result = self.parse_or()
            self.next()
            return result
        if token.startswith('"'):
            return phrase_docs(self.index, token.strip('"'))
        return term_docs(self.index, token)


def boolean_search(index, query):
    return sorted(Parser(index, query).parse_or())