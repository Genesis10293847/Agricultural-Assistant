"""knowledge.py - the knowledge base for Agri Assistant (no vectors, no embeddings).

Replaces vector.py. Everything here is computed from YOUR text only:

    corpus.md      all documents merged into one Markdown file
    glossary.json  hand-written term map (e.g. "lupa" -> ["soil", "land"])

Pipeline for each question
    0. profanity filter  - offline word list (English + Filipino), refuses rude input
    1. language gate     - English only; Filipino accepted just for glossary.json terms
    2. query expansion   - glossary adds synonyms that the documents actually use
    3. BM25 search       - lexical ranking over sections of corpus.md (pure Python)
    4. relevance gate    - refuse if too few of the question's terms are found
    5. constrained LLM   - answer ONLY from the excerpts, as JSON with verbatim quotes
    6. verification      - every quote and number must really appear in the excerpts,
                           otherwise the answer is discarded and a refusal is shown

corpus.md format
    # Document title            <- one per source document (shown as the source)
    ## Section heading          <- topic sections inside the document
    <!-- p. 12 -->              <- page marker, applies until the next marker
    Normal paragraphs and Markdown tables ( | a | b | ) go underneath.
"""
from __future__ import annotations

import json
import math
import re
from collections import Counter
from pathlib import Path

BASE = Path(__file__).resolve().parent
CORPUS_PATH = BASE / "corpus.md"
GLOSSARY_PATH = BASE / "glossary.json"

MAX_WORDS = 220  # target chunk size; tables are kept whole where possible

LANGUAGE_MSG = (
    "I can only answer questions written in English. A few Filipino farming terms "
    "(such as \"lupa\" or \"palay\", see glossary.json) are understood, but other "
    "Filipino words are not. Please rephrase your question."
)
NO_MATCH_MSG = (
    "I don't have information on that in the loaded documents. "
    "Try different keywords, or ask about a topic covered by the documents."
)
UNVERIFIED_MSG = (
    "I found related passages, but could not produce an answer that I can "
    "verify against them, so I'm not going to guess. See the sources below."
)

TOKEN_RE = re.compile(r"[^\W_]+", re.UNICODE)
PAGE_RE = re.compile(r"<!--\s*p\.?\s*(\d+)\s*-->", re.IGNORECASE)

# ------------------------------------------------------------ word lists
_EN = """a an and are as at be been being but by can could did do does doing for from
had has have having he her here hers him his how i if in into is it its just me
more most my no nor not of on or our out over she should so some such than that
the their them then there these they this those to too under up us very was we
were what when where which while who whom why will with would you your yours
tell show give list please kindly about any many much also s t define meaning mean means explain describe""".split()

_FIL = """ang ng sa mga at ay na para paano saan ilan ilang gaano magkano ba po ko mo
namin natin ninyo nila kung may mayroon ito iyan yan dito doon lang din rin ni
kay si ano alin sino kailan bakit kanino akin iyo atin amin kami tayo kayo sila
ako ikaw siya pero o kasi kaya hindi wala meron yung iyong nito niyan nila
mula hanggang pagkatapos bago habang upang dahil""".split()

STOP = set(_EN) | set(_FIL)

# Function words of other languages that are NOT also English/Filipino words.
# If any appears (and is not in your corpus), the message is treated as being in an
# unsupported language, even when other words in it are known. Edit freely.
FOREIGN_MARKERS = set("""
es el los las del de en y que qué cuál cuáles cómo cuánto cuántos dónde cuándo
quién por qué está están pero también sobre entre esta este ese esa su se lo al
le la les des du est sont quel quelle quels comment pourquoi où et dans avec cette
qui quoi ce ces mais aussi
yang dan untuk dengan apa bagaimana berapa adalah ini itu pada saya tidak dari
ti ken nga ania kasano mano kadagiti iti dagiti ngay
unsa pila asa giunsa ug
der die das und ist nicht wie was wo warum mit für ein eine
""".split())
PROFANITY_MSG = (
    "Please keep questions respectful. I can only help with questions about "
    "the loaded agricultural documents."
)

# English + Filipino profanity, matched as WHOLE words so farm terms such as
# "assess", "shiitake" or "cocktail" are never flagged. Deliberately leaves out
# words with real agricultural meaning (hayop, tae, cock, ass...). Add your own
# words here, or one per line in profanity_extra.txt next to this file.
PROFANITY = set("""
fuck fucker fucking fucked motherfucker shit shitty bullshit bitch asshole bastard
dick cunt slut whore piss pissed damn dumbass jackass douche wtf stfu
putang putangina tangina gago gaga tarantado ulol bobo tanga puta pakyu pakshet
punyeta pucha bwisit bwiset siraulo kupal pokpok burat kantot supot
""".split())
# long, unambiguous words that are also caught when buried in other text (e.g. "xfuckx")
PROFANITY_SUBSTRINGS = ("fuck", "putangina", "tangina", "motherfucker")  # not "cunt": Scunthorpe problem

_LEET = str.maketrans({"0": "o", "1": "i", "3": "e", "4": "a", "5": "s", "7": "t", "@": "a", "$": "s", "!": "i"})
_EXTRA_PROFANITY = BASE / "profanity_extra.txt"
if _EXTRA_PROFANITY.exists():
    PROFANITY |= {w.strip().lower() for w in _EXTRA_PROFANITY.read_text(encoding="utf-8").splitlines()
                  if w.strip() and not w.startswith("#")}

MIN_QUERY_TERMS = 2  # fewer meaningful words than this -> passages only, no LLM
# A single topic word inside a real question ("Ano ang soil?", "What is rice?") is still a question.
_QWORD_RE = re.compile(
    r"\b(what|which|who|where|when|how|why|ano|alin|sino|saan|kailan|paano|bakit|ilan|ilang|gaano|magkano)\b",
    re.IGNORECASE,
)
SHORT_QUERY_HINT = (
    "Tip: one-word searches only show the matching passages. "
    "Ask a full question, for example \"What is the soil type?\", to get a written answer."
)

NO_EXPLANATION_MSG = (
    "The documents describe this but don't explain why. "
    "Here is what they say about it:"
)
# "why" questions are only answered when a retrieved section gives a reason.
_WHY_RE = re.compile(r"\b(why|bakit|reasons?|causes?|caused|dahilan|sanhi)\b", re.IGNORECASE)
_CAUSAL_RE = re.compile(
    r"\b(because|due to|caused|causes?|owing to|as a result|result of|results from|"
    r"resulting|leads? to|led to|attributed|reasons?|therefore|thus|kaya|dahil|sanhi|dahilan)\b",
    re.IGNORECASE,
)

NEGATION_MSG = (
    "I can't reliably answer questions about what something is NOT: I match the words "
    "in your question, and a word like \"not\" can't be searched for. "
    "Here is what the documents say about the topic:"
)
_NEG_RE = re.compile(
    r"\b(not|never|without|except|excluding|other than|aside from|apart from|"
    r"hindi|wala|walang|huwag|maliban)\b|n't\b",
    re.IGNORECASE,
)

# Filipino function words are NOT accepted: only the terms listed in glossary.json are.
# (Words shared with English, e.g. "at" or "may", are left alone.)
FILIPINO_ONLY = (set(_FIL) | set("hindi wala walang huwag maliban nang lamang pa opo oo".split())) - set(_EN)

# "What is lupa?" -> answered straight from glossary.json, no model involved.
_DEFINE_RE = re.compile(
    r"^\s*(?:what\s+is|what's|what\s+does|meaning\s+of|define)\s+(?:the\s+|a\s+|an\s+)?(.+?)(?:\s+mean)?\s*\??\s*$",
    re.IGNORECASE,
)

UNKNOWN_RATIO = 0.3  # reject if more than this share of words is unrecognised


def _stem(w: str) -> str:
    """Very light plural stemming, applied to both documents and questions."""
    if len(w) > 4 and w.endswith("ies"):
        return w[:-3] + "y"
    if len(w) > 4 and w.endswith("sses"):
        return w[:-2]
    if len(w) > 3 and w.endswith("s") and not w.endswith("ss"):
        return w[:-1]
    return w


def _terms(text: str) -> list[str]:
    """Searchable terms: lowercase, stopwords removed, light stemming."""
    out = []
    for t in TOKEN_RE.findall(text.lower()):
        if t in STOP or (len(t) == 1 and t.isalpha()):
            continue
        out.append(_stem(t))
    return out


def _norm(text: str) -> str:
    """Normalisation used when checking quotes: words only, lowercase."""
    return " ".join(TOKEN_RE.findall(text.lower()))


_NUM_RE = re.compile(r"\d[\d,]*\.?\d*")


def _numbers(text: str) -> set[str]:
    nums = set()
    for n in _NUM_RE.findall(text):
        n = n.replace(",", "").rstrip(".")
        if len(n) > 1:  # ignore single digits (list numbering, "1 of 2" etc.)
            nums.add(n)
    return nums


def contains_profanity(text: str, allow: set[str] | frozenset = frozenset()) -> bool:
    """Offline word-list check. Handles simple obfuscation (f*ck, sh1t, f u c k,
    plurals / -ing / -ed). `allow` = words that appear in your own corpus and
    are therefore never flagged. It is a filter, not a guarantee."""
    base = text.lower().translate(_LEET)
    base = re.sub(r"(?<![a-z])(?:[a-z] ){2,}[a-z](?![a-z])",
                  lambda m: m.group(0).replace(" ", ""), base)     # "f u c k" -> "fuck"
    # a '*' inside a word may hide a vowel (f*ck, sh*t), so try each one
    for fill in ("", "u", "i", "a", "o", "e"):
        t = re.sub(r"(?<=[a-z])[*._\-](?=[a-z*])", "", base) if fill == "" else base.replace("*", fill)
        for w in TOKEN_RE.findall(t):
            if w in allow:
                continue
            variants = {w}
            for suf in ("s", "es", "ing", "ed", "er", "y"):
                if w.endswith(suf) and len(w) - len(suf) >= 3:
                    variants.add(w[: -len(suf)])
            if variants & PROFANITY:
                return True
        squashed = "".join(TOKEN_RE.findall(t))
        if any(b in squashed for b in PROFANITY_SUBSTRINGS if b not in allow):
            return True
    return False


# ------------------------------------------------------------ corpus parsing
def _split_table(block: str, max_words: int) -> list[str]:
    """Split an oversized Markdown table by rows, repeating the header."""
    lines = block.split("\n")
    header, rows = lines[:2], lines[2:]
    parts, cur, words = [], [], 0
    for r in rows:
        w = len(r.split())
        if cur and words + w > max_words:
            parts.append("\n".join(header + cur))
            cur, words = [], 0
        cur.append(r)
        words += w
    if cur:
        parts.append("\n".join(header + cur))
    return parts or [block]


def _split_text(block: str, max_words: int) -> list[str]:
    sentences = re.split(r"(?<=[.!?])\s+", block)
    parts, cur, words = [], [], 0
    for s in sentences:
        w = len(s.split())
        if cur and words + w > max_words:
            parts.append(" ".join(cur))
            cur, words = [], 0
        cur.append(s)
        words += w
    if cur:
        parts.append(" ".join(cur))
    return parts


def _is_table(block: str) -> bool:
    lines = [l for l in block.split("\n") if l.strip()]
    return len(lines) >= 2 and all(l.lstrip().startswith("|") for l in lines)


def _pack(buf_lines: list[str]) -> list[str]:
    """Turn the lines under one heading/page into chunks of about MAX_WORDS."""
    text = "\n".join(buf_lines).strip()
    if not text:
        return []
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    pieces = []
    for p in paragraphs:
        if len(p.split()) > MAX_WORDS * 1.5:
            pieces.extend(_split_table(p, MAX_WORDS) if _is_table(p) else _split_text(p, MAX_WORDS))
        else:
            pieces.append(p)
    chunks, cur, words = [], [], 0
    for p in pieces:
        w = len(p.split())
        if cur and words + w > MAX_WORDS:
            chunks.append("\n\n".join(cur))
            cur, words = [], 0
        cur.append(p)
        words += w
    if cur:
        chunks.append("\n\n".join(cur))
    return chunks


_COMMENT_RE = re.compile(r"<!--(?!\s*p\.?\s*\d+\s*-->).*?-->", re.DOTALL | re.IGNORECASE)


def parse_corpus(text: str) -> list[dict]:
    text = _COMMENT_RE.sub("", text)  # drop notes/comments, keep page markers
    source, section, page = "Untitled document", "", None
    buf: list[str] = []
    chunks: list[dict] = []

    def flush():
        for c in _pack(buf):
            chunks.append(
                {"id": len(chunks), "source": source, "section": section, "page": page, "text": c}
            )
        buf.clear()

    for line in text.splitlines():
        s = line.strip()
        m = PAGE_RE.fullmatch(s)
        if m:
            flush()
            page = int(m.group(1))
        elif s.startswith("# ") and not s.startswith("##"):
            flush()
            source, section, page = s[2:].strip(), "", None
        elif s.startswith("##"):
            flush()
            section = s.lstrip("#").strip()
        else:
            buf.append(line)
    flush()
    return chunks


def _label(c: dict) -> str:
    parts = [c["source"]]
    if c["section"]:
        parts.append(c["section"])
    if c["page"] is not None:
        parts.append(f"p. {c['page']}")
    return ", ".join(parts)


# ------------------------------------------------------------ knowledge base
class KnowledgeBase:
    K1, B = 1.5, 0.75

    def __init__(self, corpus_path: Path = CORPUS_PATH, glossary_path: Path = GLOSSARY_PATH):
        corpus_path, glossary_path = Path(corpus_path), Path(glossary_path)
        if not corpus_path.exists():
            raise FileNotFoundError(
                f"{corpus_path.name} not found. Put your merged Markdown file next to knowledge.py."
            )
        self.chunks = parse_corpus(corpus_path.read_text(encoding="utf-8"))
        if not self.chunks:
            raise ValueError(f"{corpus_path.name} has no usable text.")
        self.glossary: dict[str, list[str]] = {}
        if glossary_path.exists():
            raw = json.loads(glossary_path.read_text(encoding="utf-8"))
            self.glossary = {
                k.lower(): [str(x) for x in v]
                for k, v in raw.items()
                if not k.startswith("_") and isinstance(v, list)
            }
        for c in self.chunks:
            c["label"] = _label(c)
        self._build_index()

    # ---- index
    def _build_index(self):
        self.tf, self.dl = [], []
        df: Counter = Counter()
        for c in self.chunks:
            # headings are searchable and counted twice to give them a little extra weight
            terms = _terms(c["section"]) * 2 + _terms(c["source"]) + _terms(c["text"])
            tf = Counter(terms)
            self.tf.append(tf)
            self.dl.append(len(terms))
            df.update(tf.keys())
        n = len(self.chunks)
        self.avgdl = (sum(self.dl) / n) or 1.0
        self.idf = {t: math.log(1 + (n - d + 0.5) / (d + 0.5)) for t, d in df.items()}
        self.vocab = set(df)
        self.raw_vocab = {w for c in self.chunks for w in TOKEN_RE.findall(c["text"].lower())}

    def _bm25(self, i: int, term: str) -> float:
        f = self.tf[i].get(term, 0)
        if not f:
            return 0.0
        norm = f + self.K1 * (1 - self.B + self.B * self.dl[i] / self.avgdl)
        return self.idf[term] * f * (self.K1 + 1) / norm

    # ---- stats for the sidebar
    def summary(self) -> list[dict]:
        docs: dict[str, dict] = {}
        for c in self.chunks:
            d = docs.setdefault(c["source"], {"sections": set(), "pages": set(), "n": 0})
            d["sections"].add(c["section"])
            if c["page"] is not None:
                d["pages"].add(c["page"])
            d["n"] += 1
        return [
            {"Document": k, "Sections": len(v["sections"]), "Pages": len(v["pages"]), "Passages": v["n"]}
            for k, v in sorted(docs.items())
        ]

    # ---- language gate
    def check_language(self, query: str) -> tuple[bool, str]:
        """Heuristic gate (no model). Rejects non-Latin scripts, words from other
        languages, and questions where too many words are unrecognised.
        Returns (ok, detail); detail lists the offending words when rejected."""
        letters = [ch for ch in query if ch.isalpha()]
        if not letters:
            return False, "no letters"
        foreign = sum(1 for ch in letters if ord(ch) > 0x24F)  # non-Latin scripts
        if foreign / len(letters) > 0.3:
            return False, "non-Latin script"
        q = query.lower()
        for key in self.glossary:  # hyphenated / multi-word glossary terms, e.g. "tag-ulan"
            if not key.isalnum():
                q = q.replace(key, " ")
        toks = [t for t in TOKEN_RE.findall(q) if len(t) > 1 and not t.isdigit()]
        if not toks:
            return True, "numbers only"
        gl = set(self.glossary)
        gl_terms = {w for v in self.glossary.values() for x in v for w in TOKEN_RE.findall(x.lower())}

        def known(t):
            return (t in STOP or t in self.raw_vocab or _stem(t) in self.vocab
                    or t in gl or t in gl_terms)

        markers = [t for t in toks
                   if (t in FOREIGN_MARKERS or t in FILIPINO_ONLY)
                   and t not in self.raw_vocab and t not in gl]
        if markers:
            return False, "other-language words: " + ", ".join(dict.fromkeys(markers))
        unknown = [t for t in toks if not known(t)]
        if unknown and len(unknown) / len(toks) > UNKNOWN_RATIO:
            return False, "not recognised: " + ", ".join(dict.fromkeys(unknown))
        return True, "ok"

    # ---- query expansion
    def expand(self, query: str) -> tuple[list[list[str]], dict[str, list[str]]]:
        """Returns (groups, glossary_hits). Each group is one concept: the user's
        word plus any glossary synonyms. A group counts as matched if ANY member is."""
        q = query.lower()
        groups: list[list[str]] = []
        hits: dict[str, list[str]] = {}
        used: set[str] = set()
        seen_heads: set[str] = set()

        for key, syns in self.glossary.items():  # phrases / hyphenated keys
            if not key.isalnum() and key in q:
                hits[key] = syns
                used.update(TOKEN_RE.findall(key))
                g = list(dict.fromkeys(_terms(key) + [x for s in syns for x in _terms(s)]))
                if g:
                    groups.append(g)

        for t in TOKEN_RE.findall(q):
            if t in used or t in STOP or (len(t) == 1 and t.isalpha()):
                continue
            head = _stem(t)
            if head in seen_heads:
                continue
            seen_heads.add(head)
            syns = self.glossary.get(t) or self.glossary.get(head)
            group = [head]
            if syns:
                hits[t] = syns
                group += [x for s in syns for x in _terms(s)]
            groups.append(list(dict.fromkeys(group)))
        return groups, hits

    # ---- search
    def search(self, query: str, k: int = 3, min_coverage: float = 0.5):
        groups, hits = self.expand(query)
        if not groups:
            return [], hits
        scored = []
        for i in range(len(self.chunks)):
            covered, total = 0, 0.0
            for g in groups:
                s = max(self._bm25(i, t) for t in g)
                if s > 0:
                    covered += 1
                    total += s
            if covered and covered / len(groups) >= min_coverage:
                scored.append((total, covered / len(groups), i))
        scored.sort(reverse=True)
        results = []
        for score, cov, i in scored[:k]:
            r = dict(self.chunks[i])
            r["score"], r["coverage"] = round(score, 2), round(cov, 2)
            results.append(r)
        return results, hits


# ------------------------------------------------------------ constrained LLM
SCHEMA = {
    "type": "object",
    "properties": {
        "found": {"type": "boolean"},
        "answer": {"type": "string"},
        "quotes": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["found", "answer", "quotes"],
}

PROMPT = """You answer questions using ONLY the numbered excerpts below. They come from a closed set of agricultural documents about the Cordillera Region.

Rules:
1. Use no outside knowledge. If the excerpts do not contain the answer, set "found" to false and leave "answer" empty.
2. Write the answer directly in English, in 1-3 short plain sentences that state the facts, and say where they apply (area, crop, year) when the excerpt says so. Never mention "excerpts", "passages", "documents" or "the text", and never use quotation marks inside the answer. If the user asks for a table or comparison, use a Markdown table. Use only numbers that appear in the excerpts.
3. If the question asks why or what causes something, answer only if an excerpt states the reason. If the excerpts only describe the fact without a reason, set "found" to false.
4. If the question is garbled, incomplete or does not make sense as a question, set "found" to false.
5. In "quotes", copy the exact words from the excerpts that support your answer, verbatim (a short phrase or one table row each). Never change wording or numbers.
Format example (unrelated to the question): {{"found": true, "answer": "Mangoes in the sample area are harvested between April and June.", "quotes": ["harvested between April and June"]}}
{notes}
Excerpts:
{excerpts}

Question: {question}
"""


def build_prompt(question: str, results: list[dict], hits: dict[str, list[str]]) -> str:
    notes = ""
    if hits:
        pairs = "; ".join(f"'{k}' means {', '.join(v)}" for k, v in hits.items())
        notes = f"6. Term notes from the project glossary: {pairs}.\n"
    excerpts = "\n\n".join(f"[{i}] ({r['label']})\n{r['text']}" for i, r in enumerate(results, 1))
    return PROMPT.format(notes=notes, excerpts=excerpts, question=question)


def _call_llm(model: str, prompt: str) -> str:
    import ollama  # imported lazily so the rest works without Ollama

    resp = ollama.chat(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        format=SCHEMA,
        options={"temperature": 0, "num_predict": 600, "num_ctx": 6144},
    )
    return resp["message"]["content"]


def verify(payload: dict, results: list[dict]) -> tuple[bool, str, list[dict]]:
    """Checks quotes and numbers against the retrieved excerpts.
    Returns (ok, reason, cited_sources)."""
    quotes = [q for q in payload.get("quotes", []) if isinstance(q, str) and q.strip()]
    if not quotes:
        return False, "no supporting quotes", []
    norm_chunks = [(_norm(r["text"]), r) for r in results]
    cited: dict[int, dict] = {}
    for q in quotes:
        nq = _norm(q)
        if len(nq.split()) < 2:
            return False, f"quote too short: {q!r}", []
        match = next((r for nc, r in norm_chunks if nq in nc), None)
        if match is None:
            return False, f"quote not found in sources: {q!r}", []
        cited.setdefault(match["id"], dict(match, quotes=[]))["quotes"].append(q)
    allowed = set().union(*(_numbers(r["text"]) for r in results))
    bad = _numbers(payload.get("answer", "")) - allowed
    if bad:
        return False, f"numbers not in sources: {sorted(bad)}", []
    return True, "ok", list(cited.values())


_META_RE = re.compile(r"\b(excerpts?|passages?|provided (?:text|documents?))\b", re.IGNORECASE)


def _clean_answer(text: str) -> str:
    """Removes quotation marks and sentences that talk about 'the excerpts'."""
    a = text.replace("\u201c", "").replace("\u201d", "").replace('"', "").strip()
    if "|" not in a:  # leave tables alone
        sents = re.split(r"(?<=[.!?])\s+", a)
        kept = [x for x in sents if not _META_RE.search(x)]
        if kept:
            a = " ".join(kept)
    return a.strip()


def generate(model: str, question: str, results: list[dict], hits: dict, strict: bool = True) -> dict:
    prompt = build_prompt(question, results, hits)
    try:
        payload = json.loads(_call_llm(model, prompt))
    except Exception as e:  # Ollama down, model missing, bad JSON...
        return {"status": "error", "message": f"Could not get an answer from the model: {e}"}
    if not payload.get("found") or not str(payload.get("answer", "")).strip():
        return {"status": "refused", "reason": "not_in_excerpts", "message": NO_MATCH_MSG, "related": results}
    ok, reason, cited = verify(payload, results)
    if ok:
        return {"status": "answer", "answer": _clean_answer(payload["answer"]), "sources": cited, "verified": True}
    if strict:
        return {"status": "refused", "reason": reason, "message": UNVERIFIED_MSG, "results": results}
    return {"status": "answer", "answer": _clean_answer(payload["answer"]), "sources": results, "verified": False}


def ask(kb: KnowledgeBase, question: str, model: str | None = None, k: int = 3,
        min_coverage: float = 0.5, use_llm: bool = True, strict: bool = True) -> dict:
    """Single entry point used by the app."""
    if contains_profanity(question, kb.raw_vocab):
        return {"status": "refused", "reason": "profanity", "message": PROFANITY_MSG}
    ok, why = kb.check_language(question)
    if not ok:
        msg = LANGUAGE_MSG if why in ("non-Latin script", "no letters") else f"{LANGUAGE_MSG} ({why})"
        return {"status": "refused", "reason": f"language ({why})", "message": msg}
    results, hits = kb.search(question, k, min_coverage)
    if not results:
        return {"status": "refused", "reason": "no_match", "message": NO_MATCH_MSG}
    groups = kb.expand(question)[0]
    base = {"hits": hits, "understood": [g[0] for g in groups]}  # shown so users see how it was read
    if _NEG_RE.search(question):  # lexical search ignores negation, so don't generate
        return {"status": "passages", "results": results, "hint": NEGATION_MSG, **base}
    m = _DEFINE_RE.match(question)
    if m and m.group(1).strip().lower() in kb.glossary:  # glossary term: answer from the glossary
        term = m.group(1).strip().lower()
        meaning = ", ".join(kb.glossary[term])
        return {"status": "answer", "kind": "glossary", "sources": results, **base,
                "answer": f"\"{term}\" is a local term for: {meaning}."}
    if not use_llm or not model:
        return {"status": "passages", "results": results, **base}
    if _WHY_RE.search(question) and not any(_CAUSAL_RE.search(r["text"]) for r in results):
        # asked for a reason, but nothing retrieved gives one: show facts, don't invent a cause
        return {"status": "passages", "results": results, "hint": NO_EXPLANATION_MSG, **base}
    if len(groups) < MIN_QUERY_TERMS and not _QWORD_RE.search(question):  # bare keyword: no generation
        return {"status": "passages", "results": results, "hint": SHORT_QUERY_HINT, **base}
    out = generate(model, question, results, hits, strict)
    out.update(base)
    return out