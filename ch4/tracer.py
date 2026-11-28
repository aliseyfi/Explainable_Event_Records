"""Code tracer of Section 4.3.4.

A tagged sentence passes if it contains the lemma of a cited record's trigger, or the head words of at
least two of that record's fillers. Untagged sentences and tags that name no given record do not pass.
The tracer cannot tell whether a sentence states an event, so its rate is passed sentences over all
sentences; the checker's labels give the reported grounding rate (event-stating sentences only).

spaCy (en_core_web_sm) gives lemmas and filler heads; without it a crude fallback is used.
"""
import re
from functools import lru_cache

try:
    import spacy
    _NLP = spacy.load("en_core_web_sm", disable=["ner"])
except Exception:  # pragma: no cover
    _NLP = None

_STOP = set("a an the of in on at to for by with from and or but his her its their this that these those".split())


def _crude_lemma(w):
    w = w.lower()
    for suf in ("ings", "ing", "ied", "ies", "ed", "es", "s"):
        if w.endswith(suf) and len(w) - len(suf) >= 3:
            return w[: -len(suf)] + ("y" if suf in ("ied", "ies") else "")
    return w


@lru_cache(maxsize=200000)
def lemmas(text):
    if _NLP is not None:
        return frozenset(t.lemma_.lower() for t in _NLP(text) if not t.is_punct)
    return frozenset(_crude_lemma(w) for w in re.findall(r"\w+", text))


@lru_cache(maxsize=200000)
def head_lemma(phrase):
    """Lemma of the syntactic head of a filler phrase (its root); fallback: last content word."""
    if _NLP is not None:
        doc = _NLP(phrase)
        roots = [t for t in doc if t.head == t and not t.is_punct]
        if roots:
            return roots[0].lemma_.lower()
    words = [w for w in re.findall(r"\w+", phrase) if w.lower() not in _STOP]
    return _crude_lemma(words[-1]) if words else ""


def trigger_lemma(trigger):
    ls = lemmas(trigger)
    return head_lemma(trigger) if len(ls) != 1 else next(iter(ls))


def sentence_passes(sent_plain, cited_records):
    sl = lemmas(sent_plain)
    for r in cited_records:
        if trigger_lemma(r["trigger"]) in sl:
            return True
        heads = {head_lemma(f["text"]) for f in r["fillers"].values()} - {""}
        if len(heads & sl) >= 2:
            return True
    return False


def score_summary(parsed, records):
    """parsed = citations.parse_summary(...). Adds 'tracer_pass' per sentence; returns the rate."""
    by_id = {r["rid"]: r for r in records}
    n_pass = 0
    for s in parsed:
        ok = bool(s["cited"]) and sentence_passes(s["plain"], [by_id[t] for t in s["cited"]])
        s["tracer_pass"] = ok
        n_pass += ok
    return n_pass / len(parsed) if parsed else 0.0
