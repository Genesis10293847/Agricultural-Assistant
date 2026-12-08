import difflib
import math
import re
import sys
import unicodedata
from collections import Counter
from pathlib import Path

from langchain_core.documents import Document

try:
    from langchain_text_splitters import RecursiveCharacterTextSplitter
except ImportError:
    from langchain.text_splitter import RecursiveCharacterTextSplitter

MD_DIR = "md"
CHUNK_SIZE, CHUNK_OVERLAP = 1000, 200 

FRONT_MATTER = re.compile(r"\A---\n(.*?)\n---\n", re.S)
GUIDE_HEAD = re.compile(
    r"^# (?!\*)(.+?)\n+> \*{0,2}Source:\*{0,2} (.+?) \| \*{0,2}Pages:\*{0,2} (\d+)[^\n]*\n", re.M)
HTML_TAG = re.compile(r"</?(?:u|b|i|em|strong|span|br|sup|sub|font|mark)\b[^>]*>", re.I)
PAGE_NUM_LINE = re.compile(r"^[ \t]*\d{1,3}[ \t]*$\n?", re.M)
BOILERPLATE = re.compile(r"AGRICULTURAL TRAINING INSTITUTE|Developed and Produced by|Telefax No|ati_car@", re.I)


def md_files(md_dir=MD_DIR, files=None):
    return [Path(f) for f in files] if files else sorted(Path(md_dir).rglob("*.md"))


def unescape(text):
    """Undo Markdown backslash escapes (\\# \\> \\*\\* 5\\.) and trailing line-break backslashes, which
    some converters or editors add and which would hide the '# title' / '> **Source:**' header."""
    text = re.sub(r"\\([\\`*_{}\[\]()#+\-.!>|~])", r"\1", text)
    return re.sub(r"\\[ \t]*$", "", text, flags=re.M)


LIST_ITEM = re.compile(r"^\s*(?:[-*+]|\d+\.)\s+")


def unwrap(paragraph):
    """Join hard-wrapped lines (e.g. pandoc's 72-column output) back into whole sentences.
    Each list item stays on its own line, with its wrapped continuation lines joined to it.
    Headings and table rows are never joined to their neighbours."""
    out = []
    for line in paragraph.split("\n"):
        keep_apart = (not out or LIST_ITEM.match(line)
                      or line.lstrip().startswith(("#", "|"))
                      or out[-1].lstrip().startswith("|"))
        if keep_apart:
            out.append(LIST_ITEM.sub(lambda m: m.group(0).rstrip() + " ", line.rstrip()))
        else:
            out[-1] += " " + line.strip()
    return "\n".join(out)


def clean(text):
    """Light cleanup: stray HTML tags, bare page numbers, repeated footer paragraphs."""
    text = PAGE_NUM_LINE.sub("", HTML_TAG.sub("", text))
    paras = [unwrap(p.strip()) for p in re.split(r"\n\s*\n", text)]
    return "\n\n".join(p for p in paras if p and not BOILERPLATE.search(p))


def load_documents(md_dir=MD_DIR, files=None):
    """Replaces PyPDFLoader: the PDFs are already Markdown. A merged file is split into
    one Document per guide so every passage keeps its guide title as metadata."""
    docs = []
    for path in md_files(md_dir, files):
        text = unescape(path.read_text(encoding="utf-8", errors="ignore"))
        m = FRONT_MATTER.match(text)
        text = text[m.end():] if m else text
        heads = list(GUIDE_HEAD.finditer(text))
        if not heads:
            docs.append(Document(page_content=clean(text),
                                 metadata={"title": path.stem.replace("_", " "), "source": path.name}))
            continue
        for i, h in enumerate(heads):
            end = heads[i + 1].start() if i + 1 < len(heads) else len(text)
            docs.append(Document(page_content=clean(text[h.end():end]),
                                 metadata={"title": h.group(1).strip("* "), "source": h.group(2).strip()}))
    return docs


def split_sections(text, min_len=120):
    """Cut a guide at its markdown headings so each section becomes its own passage.
    A heading with almost no text under it (e.g. a title directly above a sub-heading)
    is joined to the section that follows it."""
    out, carry = [], ""
    for part in re.split(r"\n(?=#{1,6}[ \t])", text.strip()):
        part = f"{carry}\n\n{part}".strip() if carry else part.strip()
        if len(part) < min_len:
            carry = part
            continue
        out.append(part)
        carry = ""
    if carry:
        if out:
            out[-1] += "\n\n" + carry
        else:
            out.append(carry)
    return out


def split_documents(documents, chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP):
    """Section split first (one passage per heading), then the lab's RecursiveCharacterTextSplitter
    for any section longer than chunk_size."""
    sections = [Document(page_content=sec, metadata=dict(doc.metadata))
                for doc in documents for sec in split_sections(doc.page_content)]
    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    chunks = splitter.split_documents(sections)
    counter = {}
    for c in chunks:
        n = counter.get(c.metadata["source"], 0)
        c.metadata["chunk"] = n
        counter[c.metadata["source"]] = n + 1
    return chunks


def get_index(md_dir=MD_DIR, files=None):
    """The whole 'index' is just the list of passages, rebuilt in memory (takes well under a second)."""
    return split_documents(load_documents(md_dir, files))


STOPWORDS = {"the", "a", "an", "of", "and", "or", "to", "in", "on", "for", "is", "are", "was", "were", "be",
             "it", "its", "this", "that", "these", "those", "with", "as", "by", "at", "from", "how", "what",
             "which", "who", "when", "where", "why", "do", "does", "did", "i", "you", "we", "can", "should",
             "my", "me", "about", "take", "there", "any", "tell", "ang", "ng", "mga", "sa", "ba", "ay", "na",
             "ko", "mo", "si"}

ALIASES = {
    "ampalaya": ("bitter gourd",),
    "bitter gourd": ("ampalaya",),
}

TAGALOG_REPLACEMENTS = (
    (re.compile(r"\b(?:ano\s+(?:ang|si)|ano)\b", re.I), "what is"),
    (re.compile(r"\bpaano\b", re.I), "how"),
    (re.compile(r"\b(?:magtanim|mag-tanim|pagtanim|pagtatanim)\b", re.I), "plant"),
    (re.compile(r"\b(?:gumawa|paggawa)\b", re.I), "make"),
    (re.compile(r"\b(?:patayin|pumatay)\b", re.I), "kill"),
    (re.compile(r"\bsaktan\b", re.I), "harm"),
    (re.compile(r"\bsirain\b", re.I), "destroy"),
    (re.compile(r"\bhalaman\b", re.I), "plant"),
    (re.compile(r"\bpunla\b", re.I), "seedling"),
    (re.compile(r"\bpuno\b", re.I), "tree"),
    (re.compile(r"\bkamatis\b", re.I), "tomato"),
    (re.compile(r"\bpalay\b", re.I), "rice"),
    (re.compile(r"\bmais\b", re.I), "corn"),
    (re.compile(r"\btalong\b", re.I), "eggplant"),
    (re.compile(r"\bpatatas\b", re.I), "potato"),
)
TAGALOG_QUESTION_WORD = re.compile(
    r"\b(?:ano|bakit|paano|saan|kailan|sino|alin|kanino|ilan|magkano|gaano)\b",
    re.I,
)
PROFANITY = re.compile(
    r"\b(?:fuck(?:er|ing|ed|s)?|shit(?:ty|s)?|bitch(?:es)?|asshole|bullshit|damn(?:ed)?|"
    r"puta|putang\s*ina(?:mo)?|tang\s*ina(?:mo)?|gago|tanga|bobo)\b",
    re.I,
)
HARMFUL_ACTION = re.compile(r"\b(?:kill|harm|poison|destroy|sabotage)\b", re.I)
HARMFUL_REQUEST = re.compile(
    r"\b(?:how|paano)\b.{0,60}\b(?:kill|harm|poison|destroy|sabotage)\b", re.I
)
HARMFUL_PLANT_TARGET = re.compile(
    r"\b(?:kill|harm|poison|destroy|sabotage)\s+"
    r"(?:(?:my|a|an|the|this|that|some|ang|ng)\s+){0,2}"
    r"(?:plant|crop|tree|flower|seedling|weed|weeds|tomato|rice|corn|eggplant|potato|"
    r"strawberr(?:y|ies)|pepper|lettuce|cabbage|bean|maize|fruit tree|garden plant)\b",
    re.I,
)
HARMFUL_NAMED_PLANT = re.compile(
    r"\b(?:kill|harm|poison|destroy|sabotage)\s+"
    r"(?:(?:my|a|an|the|this|that|some|ang|ng)\s+)?[a-z-]+\s+"
    r"(?:plant|crop|tree|flower|seedling)\b",
    re.I,
)
SAFE_WEED_CONTROL = re.compile(
    r"\b(?:kill|remove|control|eliminate|destroy|poison)\s+(?:(?:the|some|all|a)\s+)?"
    r"(?:weeds?|invasive plants?)\b",
    re.I,
)


def normalize_query_language(question):
    """Translate common Tagalog question forms and crop names into BM25-searchable terms."""
    normalized = unicodedata.normalize("NFKC", question)
    for pattern, replacement in TAGALOG_REPLACEMENTS:
        normalized = pattern.sub(replacement, normalized)
    return normalized


def query_language_response(question):
    """Ask users to use English when a common Tagalog question word is present."""
    normalized = unicodedata.normalize("NFKC", question)
    if TAGALOG_QUESTION_WORD.search(normalized):
        return "I can only understand English. Please ask your question in English."
    return None


def query_topic_response(question):
    """Return guidance when a question has no usable topic for keyword search."""
    normalized = normalize_query_language(question)
    terms = tokenize(normalized)
    if not terms or all(HARMFUL_ACTION.fullmatch(term) for term in terms):
        return "Please specify an agriculture topic, crop, pest, or practice you want to ask about."
    return None


def query_restriction_response(question):
    """Return a user-facing refusal for profanity or intentional requests to harm plants."""
    normalized = normalize_query_language(question)
    if PROFANITY.search(unicodedata.normalize("NFKC", question)):
        return "Please rephrase your question without profanity, and I’ll try to help with your agriculture question."
    if HARMFUL_REQUEST.search(normalized) and not SAFE_WEED_CONTROL.search(normalized):
        if HARMFUL_PLANT_TARGET.search(normalized) or HARMFUL_NAMED_PLANT.search(normalized):
            return (
                "I can’t help with intentionally harming a plant. If you’re managing weeds or "
                "dealing with a diseased or unwanted plant, tell me more and I can help find "
                "safer, appropriate management guidance."
            )
        terms = tokenize(normalized)
        if terms and all(HARMFUL_ACTION.fullmatch(term) for term in terms):
            return (
                "Please specify a pest or weed to control. I can help with safe management, "
                "but not with intentionally harming crops or plants."
            )
    return None


def stem(word):
    """Very light stemmer: 'seeds' -> 'seed', 'composting' -> 'compost', 'planted' -> 'plant'."""
    if word in {"seedbed", "series", "species"}:
        return word
    if word in {"production", "produced", "producing"}:
        return "produce"
    if word.endswith("oes") and len(word) > 5:
        return word[:-2]
    if word.endswith("ies") and len(word) > 4:
        return word[:-3] + "y"
    for suffix in ("ing", "ed", "s"):
        if word.endswith(suffix) and not word.endswith("ss") and len(word) - len(suffix) >= 4:
            return word[: -len(suffix)]
    return word


def tokenize(text):
    return [stem(w) for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOPWORDS]


WHAT_IS = re.compile(r"\s*what\s+(?:is|are)\s+(?!the\b)", re.I)
DEFINITION_HEADING = re.compile(
    r"\bwhat\s+(?:is|are)\b|\bwhat\s+[\w-]+\s+is\b|\bbiology of\b", re.I)
DEFINITION = "whatis"
STEP_HEADING = re.compile(r"\bsteps?\b", re.I)
STEP_NUMBER_HEADING = re.compile(r"\bsteps?\s+(\d+)(?:\s*[-–]\s*\d+)?", re.I)
NUMBERED_ITEM = re.compile(r"^\s*(\d+)\.\s+\S", re.M)
HOW_TO = re.compile(r"\bhow\s+(?:do|to|can|should|does)\b|\bsteps?\b|\b(?:procedure|process|method)\b", re.I)
EXPLICIT_PROCEDURE = re.compile(r"\bsteps?\b|\b(?:procedure|process|method)\b", re.I)
PROCEDURE_QUERY = re.compile(
    r"\b(?:steps?|procedure|process|method|make|making|build|building|create|creating|"
    r"prepare|preparing|propagat(?:e|ing|ion))\b", re.I)
PROCEDURE_SEQUENCE_QUERY = re.compile(
    r"\b(?:steps?|procedure|process|method|make|making|build|building|create|creating|"
    r"prepare|preparing)\b", re.I)
COMPOST_ACTION_QUERY = re.compile(
    r"\bhow\s+(?:do|to|can|should|does)\b.*\bcompost(?:ing)?\b", re.I)
GROWING_QUERY = re.compile(
    r"\b(?:grow(?:ing)?|cultivat(?:e|ing|ion)|farm(?:ing)?|rais(?:e|ing)|"
    r"plant(?:ing)?|propagat(?:e|ing|ion)|produc(?:e|es|ed|ing|tion))\b", re.I)
QUERY_ACTION_WORDS = {
    "grow", "growing", "cultivate", "cultivating", "cultivation", "cultivat",
    "farm", "farming", "raise", "raising", "rais", "plant", "planting",
    "produce", "produces", "produced", "producing", "production",
    "seed", "seedling", "seedbed", "soil", "land", "preparation", "prepare",
    "sow", "sowing", "transplant", "transplanting", "propagation", "nursery",
    "site", "selection", "step", "steps", "make", "making", "build", "building",
    "create", "creating", "process", "processing", "procedure", "method",
    "propagate", "propagating", "propagation", "propagat",
}
GROWING_GUIDANCE_HEADING = re.compile(
    r"\b(?:site selection|variety selection|site preparation|(?:soil|land) preparation|"
    r"potting medium|growing medium|planting materials?|"
    r"seed(?:ling)?(?:bed)?(?: preparation| production)?|minimum soil depths?|"
    r"root systems?|sowing|planting|"
    r"transplanting|rooting|nursery)\b", re.I)
HEADING_LINE = re.compile(r"^#{1,6}[ \t]+(.+)$", re.M)


class BM25Retriever:
    """Plain-Python BM25: scores each passage by the question's words, weighted by how rare each word is.
    Headings count extra, and crop-specific growing queries prefer matching cultivation guidance."""

    def __init__(self, chunks, k1=1.5, b=0.5, heading_boost=3):
        self.chunks, self.k1, self.b = chunks, k1, b
        self.tf = []
        for c in chunks:
            heading = " ".join(HEADING_LINE.findall(c.page_content))
            text = f"{c.metadata.get('title', '')} {c.page_content} " + (heading + " ") * heading_boost
            tf = Counter(tokenize(text))
            if DEFINITION_HEADING.search(heading):
                tf[DEFINITION] = 1
            self.tf.append(tf)
        self.length = [sum(t.values()) for t in self.tf]
        self.avg = sum(self.length) / max(len(self.length), 1)
        df = Counter(w for t in self.tf for w in t)
        n = len(chunks)
        self.idf = {w: math.log(1 + (n - d + 0.5) / (d + 0.5)) for w, d in df.items()}

    def query_terms(self, question):
        """{word: weight}. Exact query terms dominate; true aliases are lower-weight hints."""
        query_tokens = tokenize(question)
        terms = {w: 1.0 for w in query_tokens}
        for alias, alternatives in ALIASES.items():
            alias_tokens = tokenize(alias)
            if any(query_tokens[i:i + len(alias_tokens)] == alias_tokens
                   for i in range(len(query_tokens) - len(alias_tokens) + 1)):
                for alternative in alternatives:
                    for extra in tokenize(alternative):
                        terms.setdefault(extra, 0.3)
        if EXPLICIT_PROCEDURE.search(question):
            terms.setdefault("step", 0.5)
        if WHAT_IS.match(question):
            terms[DEFINITION] = 1.0
        return {w: x for w, x in terms.items() if w in self.idf}

    def invoke(self, question, k=1):
        terms = self.query_terms(question)
        topic_terms = {
            w for w in tokenize(question)
            if w not in QUERY_ACTION_WORDS and w not in STOPWORDS
        }
        explicit_procedure = bool(EXPLICIT_PROCEDURE.search(question))
        procedure_query = bool(PROCEDURE_QUERY.search(question) or COMPOST_ACTION_QUERY.search(question))
        definition_query = bool(WHAT_IS.match(question))
        prefer_growing_guidance = bool(GROWING_QUERY.search(question) and topic_terms)
        scored = []
        topic_scored = []
        growing_guidance_scored = []
        procedure_sequence = False
        for i, tf in enumerate(self.tf):
            heading = self._heading(i)
            heading_terms = set(tokenize(heading))
            topic_overlap = topic_terms.intersection(heading_terms)
            min_topic_overlap = max(1, math.ceil(len(topic_terms) * 0.6))
            topic_matches_heading = len(topic_overlap) >= min_topic_overlap
            topic_matches_passage = len(topic_terms.intersection(tf)) >= min_topic_overlap
            if definition_query and topic_terms and not topic_overlap:
                continue
            norm = self.k1 * (1 - self.b + self.b * self.length[i] / self.avg)
            score = sum(x * self.idf[w] * tf[w] * (self.k1 + 1) / (tf[w] + norm)
                        for w, x in terms.items()
                        if w in tf and not (w == "step" and explicit_procedure
                                            and topic_terms and not topic_matches_heading))
            if (score > 0 and explicit_procedure and topic_matches_heading):
                score *= 1.25
            if (score > 0 and prefer_growing_guidance and GROWING_GUIDANCE_HEADING.search(heading)
                    and topic_matches_passage):
                score *= 1.5
            if score > 0:
                scored.append((score, i))
                if (prefer_growing_guidance and topic_matches_passage
                        and GROWING_GUIDANCE_HEADING.search(heading)):
                    growing_guidance_scored.append((score, i))
                if procedure_query and topic_matches_heading:
                    topic_scored.append((score, i))
        if growing_guidance_scored:
            scored = growing_guidance_scored
        if topic_scored:
            scored = topic_scored
            if PROCEDURE_SEQUENCE_QUERY.search(question) or COMPOST_ACTION_QUERY.search(question):
                scores = {i: score for score, i in topic_scored}
                numbered = [i for i in scores if self._procedure_step_number(i) is not None]
                numbered.sort(key=lambda i: (self.chunks[i].metadata["source"],
                                             self.chunks[i].metadata.get("chunk", i), i))
                clusters = []
                cluster = []
                for i in numbered:
                    if (cluster and (
                        self.chunks[i].metadata["source"] != self.chunks[cluster[-1]].metadata["source"]
                        or self.chunks[i].metadata.get("chunk", i)
                        - self.chunks[cluster[-1]].metadata.get("chunk", cluster[-1]) > 2
                    )):
                        clusters.append(cluster)
                        cluster = []
                    cluster.append(i)
                if cluster:
                    clusters.append(cluster)
                best_cluster = max(
                    clusters,
                    key=lambda items: (len(items), sum(scores[i] for i in items)),
                    default=[],
                )
                if len(best_cluster) > 1:
                    scored = [(scores[i], i) for i in best_cluster]
                    procedure_sequence = True
        if not procedure_sequence:
            scored.sort(key=lambda s: (-s[0], s[1]))
        order = [i for _, i in scored]
        if order and HOW_TO.search(question):
            first = self._first_step(order[0])
            order = [first] + [i for i in order if i != first]
        return [self.chunks[i] for i in order[:k]]

    def _heading(self, i):
        return " ".join(HEADING_LINE.findall(self.chunks[i].page_content))

    def _procedure_step_number(self, i):
        heading_number = STEP_NUMBER_HEADING.search(self._heading(i))
        if heading_number:
            return int(heading_number.group(1))
        item = NUMBERED_ITEM.search(self.chunks[i].page_content)
        return int(item.group(1)) if item else None

    def _first_step(self, i):
        """If passage i is part of a numbered procedure ('Steps 6-7'), go back to where that procedure starts."""
        if not STEP_HEADING.search(self._heading(i)):
            return i
        while (i > 0 and self.chunks[i - 1].metadata["source"] == self.chunks[i].metadata["source"]
               and STEP_HEADING.search(self._heading(i - 1))):
            i -= 1
        return i


def get_retriever(chunks):
    return BM25Retriever(chunks)


def load_passages(chunks):
    """{(source, chunk number): passage} for every passage, used to find the next passage."""
    return {
        (c.metadata["source"], c.metadata["chunk"]):
            {"title": c.metadata.get("title", ""), "source": c.metadata["source"],
             "chunk": c.metadata["chunk"], "text": c.page_content}
        for c in chunks
    }


FOLLOW_UP_PHRASE = re.compile(
    r"^\s*(?:(?:are|is) there\s+(?:any\s+)?(?:more|other|further|next)|any\s+(?:more|other)|"
    r"what(?:'s| is)? next|what next|what (?:are|is) the next|then what|and then|go on)\b", re.I)
FOLLOW_UP_WORD = re.compile(r"^\s*(?:more|next|continue)\b", re.I)


def is_follow_up(question):
    """True for 'are there more steps?', 'next', 'continue'... questions that only make sense after an answer.
    A bare 'more'/'next' only counts when the question is that short, so 'more compost tips' still searches."""
    words = len(question.split())
    return bool((FOLLOW_UP_PHRASE.match(question) and words <= 8) or (FOLLOW_UP_WORD.match(question) and words <= 2))


def build_vocabulary(chunks):
    """Every word (6+ letters) that appears in the knowledge base, used to fix typos in questions."""
    return {w for c in chunks for w in re.findall(r"[a-z]{6,}", c.page_content.lower())}


def correct_query(query, vocabulary, cutoff=0.8):
    """Fix misspelled words using the knowledge base's own vocabulary
    ('porpagation' -> 'propagation'). Short words and words already in the vocabulary are left alone,
    since keyword search cannot match a misspelled key term at all."""
    parts = re.findall(r"[A-Za-z]+|[^A-Za-z]+", query)
    fixed = []
    for p in parts:
        w = p.lower()
        normalized = stem(w)
        if (len(w) >= 6 and w.isalpha() and w not in vocabulary
                and normalized not in vocabulary and normalized not in QUERY_ACTION_WORDS):
            close = difflib.get_close_matches(w, vocabulary, n=1, cutoff=cutoff)
            fixed.append(close[0] if close else p)
        else:
            fixed.append(p)
    return "".join(fixed)


def source_label(doc):
    return doc.metadata.get("title") or doc.metadata.get("source") or "Unknown source"


if __name__ == "__main__":
    question = " ".join(sys.argv[1:]) or "What is a strawberry?"
    refusal = query_restriction_response(question)
    if refusal:
        print(refusal)
        sys.exit(0)
    kb = Path(MD_DIR) / "merged_knowledge_base.md"
    chunks = get_index(files=[kb] if kb.is_file() else None)
    question = normalize_query_language(question)
    for n, doc in enumerate(get_retriever(chunks).invoke(
            correct_query(question, build_vocabulary(chunks)), k=1), 1):
        print(f"\n[{n}] {source_label(doc)}\n{doc.page_content}")
