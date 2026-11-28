"""Build the explainable event records of Section 4.3.1 from stored Chapter 3 pipeline output.

Expected pipeline output (one JSON object per article, JSONL; adapt `load_pipeline` if yours differs):

{
  "id": "<CNN/DailyMail id>",
  "sentences": [{"idx": 1, "start": 0, "end": 120}, ...],     # character spans in the article, 1-based idx
  "events": [
    {"trigger": "approved", "start": 431, "end": 439,         # character offsets of the trigger
     "sentence": 4, "realis": "ACTUAL", "selected": true,
     "amr_node": "a2" | null,                                  # SPRING node aligned to the trigger
     "fillers": {"ARG0": {"text": "the board", "aligned_words": ["the", "board"]},
                 "ARG1": {...}, "time": {...}, "location": {...}}}   # missing roles are absent or null
  ]
}

The record of an event holds the trigger with its offsets, the sentence number and the four role fillers,
each with its role label and aligned article words. Only selected ACTUAL events are recorded, at most five,
in article order. Selected events with no aligned AMR node are left out and counted (D2).
"""
import re
from .config import MAX_EVENTS, BLOCK_CAP_TOKENS, ROLES
from .io import read_jsonl


def load_pipeline(path):
    return {r["id"]: r for r in read_jsonl(path)}


def _fillers(ev):
    out = {}
    for role in ROLES:
        f = (ev.get("fillers") or {}).get(role)
        if f and f.get("text"):
            out[role] = {"text": f["text"], "aligned_words": list(f.get("aligned_words") or f["text"].split())}
    return out


def build_records(pipe):
    """Return (records, dropped) for one article. records carry ids E1..Ek in article order."""
    sel = [e for e in pipe["events"] if e.get("selected") and e.get("realis") == "ACTUAL"]
    sel.sort(key=lambda e: e["start"])
    sel = sel[:MAX_EVENTS]                      # Chapter 3 applies the cap before dropping unaligned triggers
    kept = [e for e in sel if e.get("amr_node")]
    dropped = len(sel) - len(kept)
    records = []
    for i, e in enumerate(kept, 1):
        records.append({
            "rid": f"E{i}", "trigger": e["trigger"], "start": e["start"], "end": e["end"],
            "sentence": e["sentence"], "fillers": _fillers(e),
        })
    return records, {"selected": len(sel), "dropped_unaligned": dropped}


def record_line(r, rid=None):
    """The line the summarizer sees, e.g. [E2] (S4) approved | ARG0: the board | ARG1: the acquisition."""
    parts = [f"[{rid or r['rid']}] (S{r['sentence']}) {r['trigger']}"]
    for role in ROLES:
        if role in r["fillers"]:
            parts.append(f"{role}: {r['fillers'][role]['text']}")
    return " | ".join(parts)


def plain_line(r):
    """Chapter 3 EVT-TEXT line: {trigger}: {ARG0}; {ARG1}; {time}; {location}, no role labels."""
    vals = [r["fillers"][role]["text"] for role in ROLES if role in r["fillers"]]
    return f"{r['trigger']}: " + "; ".join(vals) if vals else r["trigger"]


def fit_under_cap(records, counter, cap=BLOCK_CAP_TOKENS):
    """Keep records in order while the record block fits under the cap. Both quality arms get exactly these."""
    out, used = [], 0
    for r in records:
        n = counter.count(record_line(r) + "\n")
        if used + n > cap:
            break
        out.append(r); used += n
    return out


def record_block(records):
    return "\n".join(record_line(r) for r in records)


def plain_block(records):
    return "\n".join(plain_line(r) for r in records)


# ---------- code checks of E4.1 ----------

def code_checks(article, pipe, records):
    """E4.1 code checks: every offset points to the stated trigger; every aligned word occurs in the stated
    sentence. Counted per trigger and per filler (a filler fails if any of its aligned words is missing)."""
    sents = {s["idx"]: article[s["start"]:s["end"]] for s in pipe["sentences"]}
    bad_offsets, bad_fillers, n_fillers = [], [], 0
    roles = {role: 0 for role in ROLES}
    for r in records:
        if article[r["start"]:r["end"]] != r["trigger"]:
            bad_offsets.append(r["rid"])
        stoks = set(re.findall(r"\w+", sents.get(r["sentence"], "").lower()))
        for role, f in r["fillers"].items():
            roles[role] += 1
            n_fillers += 1
            pieces = [x for w in f["aligned_words"] for x in re.findall(r"\w+", w.lower())]
            if not pieces or not all(x in stoks for x in pieces):
                bad_fillers.append((r["rid"], role))
    return {"bad_offsets": bad_offsets, "bad_fillers": bad_fillers, "n_fillers": n_fillers, "roles": roles}


def sentence_text(article, pipe, idx):
    for s in pipe["sentences"]:
        if s["idx"] == idx:
            return article[s["start"]:s["end"]]
    return ""
