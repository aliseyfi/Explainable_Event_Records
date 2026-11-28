"""Checker sheets (E4.1, E4.4, D10) and their merge.

The grounding items of all three models are shuffled together and given opaque codes, so the checker
labels them blind to the model. The key that maps a code to its model is written to a separate file:
do not open it until labeling is finished.
"""
import random
from pathlib import Path

from . import config as C
from .io import write_csv, read_csv, write_jsonl
from .pipeline import delivered_records, MODELS
from .records import record_line, record_block, sentence_text, ROLES
from .stats import kappa

YES = {"y", "yes", "1", "true", "t"}
NO = {"n", "no", "0", "false", "f"}


def yn(v):
    v = (v or "").strip().lower()
    return True if v in YES else False if v in NO else None


def _packet(path, title, article, block, summary_rows=None, extra=""):
    lines = [f"# {title}", "", "## Article", "", article, "", "## Event records", "", "```", block, "```", ""]
    if summary_rows is not None:
        lines += ["## Summary, one sentence per line", ""]
        lines += [f"{s['n']}. {s['text']}" for s in summary_rows]
    if extra:
        lines += ["", extra]
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


# ---------- E4.1 evidence accuracy ----------

def evidence_sheet(recs, pipeline, articles, gold_ids, out_dir):
    ids = sorted(set(gold_ids) & set(recs))
    ids = sorted(random.Random(f"{C.SEED}-evidence").sample(ids, min(C.EVIDENCE_ARTICLES, len(ids))))
    rows = []
    for k, aid in enumerate(ids, 1):
        item = f"A{k:02d}"
        row = recs[aid]
        _packet(Path(out_dir) / "evidence_packets" / f"{item}.md", f"{item} (article {aid})", row["article"],
                record_block(row["records"]))
        for r in row["records"]:
            sent = sentence_text(articles[aid]["article"], pipeline[aid], r["sentence"])
            base = {"item": item, "article_id": aid, "record": record_line(r), "source_sentence": sent}
            rows.append({**base, "field": "trigger", "value": r["trigger"]})
            for role in ROLES:
                if role in r["fillers"]:
                    rows.append({**base, "field": role, "value": r["fillers"][role]["text"]})
    fields = ["item", "article_id", "record", "field", "value", "source_sentence", "correct", "reason"]
    write_csv(Path(out_dir) / "evidence_sheet.csv", rows, fields)
    return len(ids), len(rows)


def evidence_merge(sheet_path):
    """Table A: checked and correct per field type."""
    groups = {"Triggers": ["trigger"], "ARG0 fillers": ["ARG0"], "ARG1 fillers": ["ARG1"],
              "Time fillers": ["time"], "Location fillers": ["location"], "All fillers": ROLES}
    rows = read_csv(sheet_path)
    out = {}
    for name, fields in groups.items():
        lab = [yn(r["correct"]) for r in rows if r["field"] in fields]
        lab = [x for x in lab if x is not None]
        out[name] = (len(lab), sum(lab))
    unlabeled = sum(1 for r in rows if yn(r["correct"]) is None)
    recs = {(r["item"], r["record"]) for r in rows}
    roles = {role: len({(r["item"], r["record"]) for r in rows if r["field"] == role}) for role in ROLES}
    sample = {"articles": len({r["item"] for r in rows}), "records": len(recs),
              "role_share": {k: v / len(recs) for k, v in roles.items()} if recs else {}}
    return out, unlabeled, sample


# ---------- E4.4 grounding, blind to model ----------

def grounding_sheet(recs, traced_by_model, out_dir, n_articles=C.GROUNDING_ARTICLES):
    """traced_by_model: {"T": [...], "S": [...], "D": [...]} from step_trace on the test record summaries."""
    by = {m: {t["id"]: t for t in rows} for m, rows in traced_by_model.items()}
    common = sorted(set.intersection(*(set(v) for v in by.values())))
    ids = sorted(random.Random(f"{C.SEED}-grounding").sample(common, min(n_articles, len(common))))
    items = [(aid, m) for aid in ids for m in sorted(by)]
    random.Random(f"{C.SEED}-grounding-order").shuffle(items)
    sheet, key = [], []
    for k, (aid, m) in enumerate(items, 1):
        code = f"G{k:03d}"
        t = by[m][aid]
        _packet(Path(out_dir) / "grounding_packets" / f"{code}.md", code, recs[aid]["article"],
                record_block(delivered_records(recs[aid])), t["sentences"])
        key.append({"item": code, "article_id": aid, "model": m})
        for s in t["sentences"]:
            sheet.append({"item": code, "sentence_n": s["n"], "sentence": s["text"], "cites": " ".join(s["cited"])})
    fields = ["item", "sentence_n", "sentence", "cites", "event_stating", "supported", "reason"]
    write_csv(Path(out_dir) / "grounding_sheet.csv", sheet, fields)
    write_csv(Path(out_dir) / "KEY_grounding_do_not_open.csv", key, ["item", "article_id", "model"])
    return len(items), len(sheet)


def relabel_sheet(grounding_dir, out_dir, n=C.RELABEL_ITEMS):
    """D10: 20 items again under new codes, a week later, without looking at the first labels."""
    key = read_csv(Path(grounding_dir) / "KEY_grounding_do_not_open.csv")
    sheet = read_csv(Path(grounding_dir) / "grounding_sheet.csv")
    pick = random.Random(f"{C.SEED}-relabel").sample(key, min(n, len(key)))
    newkey, rows = [], []
    for k, it in enumerate(pick, 1):
        code = f"R{k:02d}"
        newkey.append({"item": code, "first_item": it["item"]})
        src = Path(grounding_dir) / "grounding_packets" / f"{it['item']}.md"
        dst = Path(out_dir) / "relabel_packets" / f"{code}.md"
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text(src.read_text(encoding="utf-8").replace(f"# {it['item']}", f"# {code}", 1), encoding="utf-8")
        for r in sheet:
            if r["item"] == it["item"]:
                rows.append({"item": code, "sentence_n": r["sentence_n"], "sentence": r["sentence"], "cites": r["cites"]})
    fields = ["item", "sentence_n", "sentence", "cites", "event_stating", "supported", "reason"]
    write_csv(Path(out_dir) / "relabel_sheet.csv", rows, fields)
    write_csv(Path(out_dir) / "KEY_relabel_do_not_open.csv", newkey, ["item", "first_item"])
    return len(newkey), len(rows)


def grounding_merge(grounding_dir, traced_by_model, n_boot=10000, seed=1):
    """Table B: checker counts per model, the paired cluster bootstrap, and the tracer against the checker."""
    from .stats import cluster_bootstrap
    key = {r["item"]: r for r in read_csv(Path(grounding_dir) / "KEY_grounding_do_not_open.csv")}
    sheet = read_csv(Path(grounding_dir) / "grounding_sheet.csv")
    by = {m: {t["id"]: t for t in rows} for m, rows in traced_by_model.items()}
    out = {m: {"summaries": set(), "sentences": 0, "event_stating": 0, "with_tag": 0, "supported": 0,
               "agree": 0, "agree_n": 0, "unlabeled": 0, "tracer_pass_labeled": 0} for m in by}
    per_article = {m: {} for m in by}
    for r in sheet:
        k = key[r["item"]]; m = k["model"]; o = out[m]; aid = k["article_id"]
        o["summaries"].add(r["item"]); o["sentences"] += 1
        s = next(x for x in by[m][aid]["sentences"] if x["n"] == int(r["sentence_n"]))
        o["tracer_pass_labeled"] += s["tracer_pass"]
        sup_es = per_article[m].setdefault(aid, [0, 0])
        es, sup = yn(r["event_stating"]), yn(r["supported"])
        if es is None:
            o["unlabeled"] += 1; continue
        if es:
            tagged = bool(r["cites"].strip())
            sup = bool(sup) and tagged          # an untagged event-stating sentence is not supported
            o["event_stating"] += 1; o["with_tag"] += tagged; o["supported"] += sup
            sup_es[0] += sup; sup_es[1] += 1
        else:
            sup = False
        o["agree"] += (s["tracer_pass"] == sup); o["agree_n"] += 1
    ci, diffs = cluster_bootstrap({m: {a: tuple(v) for a, v in d.items()} for m, d in per_article.items()},
                                  n_boot=n_boot, seed=seed)
    for m, o in out.items():
        o["summaries"] = len(o["summaries"])
        o["bootstrap_ci"] = ci.get(m)
        rates = [t["tracer_rate"] for t in by[m].values()]
        o["tracer_rate_all"] = sum(rates) / len(rates) if rates else float("nan")
        o["tracer_n"] = len(rates)
        tagged_all = sum(sum(bool(s["cited"]) for s in t["sentences"]) for t in by[m].values())
        passed_all = sum(sum(s["tracer_pass"] for s in t["sentences"]) for t in by[m].values())
        o["tracer_rate_tagged_all"] = passed_all / tagged_all if tagged_all else float("nan")
        o["tracer_rate_labeled"] = o["tracer_pass_labeled"] / o["sentences"] if o["sentences"] else float("nan")
    return out, diffs


def relabel_merge(grounding_dir, relabel_dir):
    """Consistency of the single checker: raw agreement and kappa, per question."""
    first = {(r["item"], r["sentence_n"]): r for r in read_csv(Path(grounding_dir) / "grounding_sheet.csv")}
    key = {r["item"]: r["first_item"] for r in read_csv(Path(relabel_dir) / "KEY_relabel_do_not_open.csv")}
    second = read_csv(Path(relabel_dir) / "relabel_sheet.csv")
    res = {}
    for q in ("event_stating", "supported"):
        a, b = [], []
        for r in second:
            f = first[(key[r["item"]], r["sentence_n"])]
            a.append(yn(f[q])); b.append(yn(r[q]))
        pairs = [(x, y) for x, y in zip(a, b) if x is not None and y is not None]
        res[q] = {"sentences": len(pairs), "agreement": sum(x == y for x, y in pairs) / len(pairs) if pairs else float("nan"),
                  "kappa": kappa(a, b)}
    return res
