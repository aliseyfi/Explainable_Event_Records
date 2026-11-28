"""TEST ONLY. Build stand-in "Chapter 3 pipeline output" from CNN/DailyMail articles with spaCy, so the Chapter 4
code can be run end to end without the real stored output. The events are verbs, the fillers come from the
dependency parse, and REALIS, selection and AMR alignment are simulated. None of it is research data.

    python tests/make_fixture.py <cnn_dailymail.json> <out_dir>
writes pipeline.jsonl, and test/train/val id lists plus a gold id list.
"""
import json, random, sys
from pathlib import Path

import spacy

nlp = spacy.load("en_core_web_sm")


def span_text(tokens):
    return " ".join(t.text for t in tokens)


def events_for(doc, rng):
    out = []
    for si, sent in enumerate(doc.sents, 1):
        dates = [e for e in sent.ents if e.label_ in ("DATE", "TIME")]
        places = [e for e in sent.ents if e.label_ in ("GPE", "LOC", "FAC")]
        for t in sent:
            if t.pos_ != "VERB":
                continue
            f = {}
            for c in t.children:
                if c.dep_ in ("nsubj", "nsubjpass") and "ARG0" not in f:
                    sub = list(c.subtree)
                    f["ARG0"] = {"text": span_text(sub), "aligned_words": [x.text for x in sub]}
                elif c.dep_ in ("dobj", "attr", "ccomp") and "ARG1" not in f:
                    sub = list(c.subtree)[:8]
                    f["ARG1"] = {"text": span_text(sub), "aligned_words": [x.text for x in sub]}
            if dates:
                f["time"] = {"text": dates[0].text, "aligned_words": [x.text for x in dates[0]]}
            if places:
                f["location"] = {"text": places[0].text, "aligned_words": [x.text for x in places[0]]}
            out.append({"trigger": t.text, "start": t.idx, "end": t.idx + len(t.text), "sentence": si,
                        "realis": "ACTUAL" if rng.random() < 0.75 else rng.choice(["GENERIC", "OTHER"]),
                        "selected": False, "amr_node": f"n{t.i}" if rng.random() < 0.95 else None, "fillers": f,
                        "_root": t.dep_ == "ROOT"})
    actual = [e for e in out if e["realis"] == "ACTUAL"]
    pick = [e for e in actual if e["_root"]][:5] or actual[:5]
    for e in pick:
        e["selected"] = True
    for e in out:
        del e["_root"]
    return out


def main():
    src, out_dir = sys.argv[1], Path(sys.argv[2])
    out_dir.mkdir(parents=True, exist_ok=True)
    arts = json.load(open(src, encoding="utf-8"))
    rng = random.Random(7)
    with open(out_dir / "pipeline.jsonl", "w", encoding="utf-8") as f:
        for a in arts:
            doc = nlp(a["article"][:6000])
            sents = [{"idx": i, "start": s.start_char, "end": s.end_char} for i, s in enumerate(doc.sents, 1)]
            f.write(json.dumps({"id": a["id"], "sentences": sents, "events": events_for(doc, rng)}) + "\n")
    ids = [a["id"] for a in arts]
    splits = {"test": ids[:60], "train": ids[60:90], "val": ids[90:]}
    for k, v in splits.items():
        json.dump([a for a in arts if a["id"] in set(v)], open(out_dir / f"articles_{k}.json", "w"))
    (out_dir / "gold_ids.txt").write_text("\n".join(ids[:40]) + "\n")
    print({k: len(v) for k, v in splits.items()})


if __name__ == "__main__":
    main()
