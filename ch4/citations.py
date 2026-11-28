"""Parse the record tags a summarizer writes, e.g. "The board approved the takeover. [E2]" or "... [E1, E3]."."""
import re

TAG = re.compile(r"\[\s*(E\d+(?:\s*[,;]\s*E\d+)*)\s*\]")
_END = re.compile(r"[.!?][\"'’”)]*")
_ABBR = re.compile(r"(?:[A-Z]|[A-Z]\.[A-Z]|U\.S|U\.K|Mr|Mrs|Ms|Dr|St|Jr|Sr|Gen|Gov|Sen|Rep|Lt|Col|No|vs|Inc|Co|Corp)")


def split_sentences(summary):
    """Split a tagged summary into sentences; tags written just after the full stop stay with their sentence."""
    text = summary.strip()
    out, i, n = [], 0, len(text)
    start = 0
    while i < n:
        m = _END.match(text, i)
        if m:
            j = m.end()
            # absorb trailing tags and spaces: ". [E2][E3]"
            while True:
                k = j
                while k < n and text[k] == " ":
                    k += 1
                t = TAG.match(text, k)
                if t:
                    j = t.end()
                    continue
                break
            word = re.search(r"(\S+)$", text[start:i])
            if text[i] == "." and word and _ABBR.fullmatch(word.group(1)) and not TAG.search(text, m.end(), j):
                i = j
                continue
            if j >= n or text[j].isspace():
                out.append(text[start:j].strip())
                while j < n and text[j].isspace():
                    j += 1
                start = i = j
                continue
            i = j
            continue
        i += 1
    if text[start:].strip():
        out.append(text[start:].strip())
    return [s for s in out if s]


def tags_of(sentence):
    ids = []
    for m in TAG.finditer(sentence):
        for x in re.split(r"\s*[,;]\s*", m.group(1)):
            if x not in ids:
                ids.append(x)
    return ids


def strip_tags(text):
    """Remove tags before the judge or the yes-or-no check sees a summary."""
    t = TAG.sub("", text)
    t = re.sub(r"\s+([.,;:!?])", r"\1", t)
    return re.sub(r"[ \t]{2,}", " ", t).strip()


def parse_summary(summary, record_ids):
    """Per sentence: text, all tags, tags that name a given record, tags that name none."""
    valid = set(record_ids)
    rows = []
    for k, s in enumerate(split_sentences(summary), 1):
        tags = tags_of(s)
        rows.append({"n": k, "text": s, "plain": strip_tags(s), "tags": tags,
                     "cited": [t for t in tags if t in valid], "invalid": [t for t in tags if t not in valid]})
    return rows
