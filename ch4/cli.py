"""Command line for the Chapter 4 run sheet. See README.md for the order of steps.

Every model call goes out as runs/requests/<name>.jsonl ({custom_id, prompt}) and comes back as
runs/responses/<name>.jsonl ({custom_id, text}). All response files are read together, keyed by custom_id.
"""
import argparse
import json
from pathlib import Path

from . import config as C
from .io import read_articles, read_jsonl, write_jsonl, read_json, write_json
from .tokens import Counter
from .records import load_pipeline
from . import pipeline as P
from . import labeling as L
from . import tables as T


def responses(out):
    d = {}
    for f in sorted((Path(out) / "responses").glob("*.jsonl")):
        for r in read_jsonl(f):
            d[r["custom_id"]] = r
    return d


def test_ids(out, n):
    recs = P.load_records(out, "test")
    return P.sample_ids(list(recs), n, "quality" if n >= len(recs) else f"sample-{n}")


def swap_ids(out):
    return P.sample_ids(list(P.load_records(out, "test")), C.SWAP_SAMPLE, "swap")


def traced(out, m):
    p = Path(out) / f"traced_{m}.jsonl"
    return read_jsonl(p) if p.exists() else None


def main(argv=None):
    ap = argparse.ArgumentParser(prog="ch4")
    ap.add_argument("--out", default="runs")
    ap.add_argument("--tokenizer", default="approx", help='"approx" for tests, or hf:<name> for the real run')
    sub = ap.add_subparsers(dest="cmd", required=True)

    b = sub.add_parser("build", help="1. records and code checks for one split")
    b.add_argument("--articles", required=True); b.add_argument("--pipeline", required=True)
    b.add_argument("--split", required=True, choices=["test", "train", "val"])

    s = sub.add_parser("summarize", help="write summarization requests")
    s.add_argument("--split", required=True, choices=["test", "train", "val"])
    s.add_argument("--model", required=True, choices=["T", "S", "D"])
    s.add_argument("--cond", default="rec", choices=["rec", "plain"])
    s.add_argument("--samples", type=int, default=1, help="2 for the DPO pairs (student, training articles)")

    sub.add_parser("trace", help="3. parse tags and run the code tracer on the test record summaries").add_argument(
        "--model", required=True, choices=["T", "S", "D"])

    w = sub.add_parser("swap", help="4. build the swaps and the swapped summarization requests")
    w.add_argument("--model", required=True, choices=["T", "S", "D"])
    w.add_argument("--articles", required=True); w.add_argument("--pipeline", required=True)

    sub.add_parser("checks", help="5. yes-or-no checks on new and original summaries").add_argument(
        "--model", required=True, choices=["T", "S", "D"])

    sub.add_parser("judge", help="6. judge requests, both orders").add_argument("--comp", required=True, choices=list(P.COMPARISONS))

    sub.add_parser("sft-data", help="T2 training data from the teacher summaries")
    sub.add_parser("dpo-pairs", help="T3 preference pairs from two student samples per training article")

    sh = sub.add_parser("sheets", help="checker sheets")
    sh.add_argument("kind", choices=["evidence", "grounding", "relabel"])
    sh.add_argument("--articles"); sh.add_argument("--pipeline"); sh.add_argument("--gold-ids", help="file, one id per line")

    sub.add_parser("tables", help="fill Tables A to F from everything in --out")

    a = ap.parse_args(argv)
    out = Path(a.out)
    counter = Counter(a.tokenizer)

    if a.cmd == "build":
        stats = P.step_build(read_articles(a.articles), load_pipeline(a.pipeline), a.split, counter, out)
        write_json(out / f"build_stats_{a.split}.json", stats)
        print(json.dumps(stats, indent=1))

    elif a.cmd == "summarize":
        recs = P.load_records(out, a.split)
        ids = sorted(recs)
        name = f"sum_{a.model}_{a.cond}_{a.split}" + (f"_x{a.samples}" if a.samples > 1 else "")
        n = P.step_summarize_requests(recs, a.model, a.cond, ids, out / "requests" / f"{name}.jsonl", a.samples)
        print(f"{n} requests -> {out / 'requests' / (name + '.jsonl')}")

    elif a.cmd == "trace":
        rows = P.step_trace(P.load_records(out, "test"), responses(out), a.model, "rec", out / f"traced_{a.model}.jsonl")
        n = len(rows)
        print(f"{n} summaries traced; with a valid tag: {sum(r['has_valid_tag'] for r in rows)}; "
              f"mean tracer rate: {sum(r['tracer_rate'] for r in rows)/max(n,1):.3f}")

    elif a.cmd == "swap":
        t = traced(out, a.model)
        specs = P.step_swap(P.load_records(out, "test"), load_pipeline(a.pipeline), read_articles(a.articles), t,
                            a.model, swap_ids(out), counter, out)
        el = [s for s in specs if s["eligible"]]
        reasons = {}
        for s in specs:
            if not s["eligible"]:
                reasons[s["reason"]] = reasons.get(s["reason"], 0) + 1
        print(f"{len(el)} of {len(specs)} eligible; D7 met for {sum(s['d7_met'] for s in el)}; "
              f"over the cap after the swap {sum(s['over_cap'] for s in el)}; not eligible: {reasons}")

    elif a.cmd == "checks":
        specs = read_jsonl(out / f"swap_specs_{a.model}.jsonl")
        n = P.step_check_requests(specs, traced(out, a.model), responses(out), a.model,
                                  out / "requests" / f"check_{a.model}.jsonl")
        print(f"{n} check requests -> {out / 'requests' / f'check_{a.model}.jsonl'}")

    elif a.cmd == "judge":
        n = P.step_judge_requests(P.load_records(out, "test"), responses(out), a.comp,
                                  test_ids(out, C.QUALITY_SAMPLE), out / "requests" / f"judge_{a.comp}.jsonl")
        print(f"{n} judge requests -> {out / 'requests' / f'judge_{a.comp}.jsonl'}")

    elif a.cmd == "sft-data":
        r = responses(out)
        log = {}
        for split in ("train", "val"):
            log[split] = P.step_sft_data(P.load_records(out, split), r, out / "training" / f"sft_{split}.jsonl")
        write_json(out / "training" / "sft_log.json", log)
        print(json.dumps(log, indent=1))

    elif a.cmd == "dpo-pairs":
        r = responses(out)
        log = {}
        for split in ("train", "val"):
            log[split] = P.step_dpo_pairs(P.load_records(out, split), r, out / "training" / f"dpo_{split}.jsonl")
        write_json(out / "training" / "dpo_log.json", log)
        print(json.dumps(log, indent=1))

    elif a.cmd == "sheets":
        lab = out / "labels"
        if a.kind == "evidence":
            gold = [l.strip() for l in open(a.gold_ids) if l.strip()]
            n, k = L.evidence_sheet(P.load_records(out, "test"), load_pipeline(a.pipeline), read_articles(a.articles), gold, lab)
            print(f"{n} gold articles, {k} fields -> {lab / 'evidence_sheet.csv'}")
        elif a.kind == "grounding":
            tb = {m: traced(out, m) for m in "TSD" if traced(out, m)}
            n, k = L.grounding_sheet(P.load_records(out, "test"), tb, lab)
            print(f"{n} summaries (blind), {k} sentences -> {lab / 'grounding_sheet.csv'}")
        else:
            n, k = L.relabel_sheet(lab, lab)
            print(f"{n} summaries, {k} sentences -> {lab / 'relabel_sheet.csv'}")

    elif a.cmd == "tables":
        print(collect_tables(out))


def collect_tables(out):
    out = Path(out)
    lab = out / "labels"
    r = responses(out)
    parts = []
    bs = out / "build_stats_test.json"
    if (lab / "evidence_sheet.csv").exists() and bs.exists():
        ev, unl, sample = L.evidence_merge(lab / "evidence_sheet.csv")
        parts.append("**Table A. Evidence accuracy (E4.1)**\n\n" + T.table_a(ev, sample, read_json(bs))
                     + (f"\n\n({unl} fields not yet labeled)" if unl else ""))
    tb = {m: traced(out, m) for m in "TSD" if traced(out, m)}
    if (lab / "grounding_sheet.csv").exists() and tb:
        g, diffs = L.grounding_merge(lab, tb)
        parts.append("**Table B. Explanation grounding (E4.4)**\n\n" + T.table_b(g, diffs))
        if (lab / "relabel_sheet.csv").exists() and any(row.get("supported") for row in L.read_csv(lab / "relabel_sheet.csv")):
            rl = L.relabel_merge(lab, lab)
            parts.append("Checker consistency (D10): " + "; ".join(
                f"{q}: {v['agreement']*100:.1f}% agreement, kappa {v['kappa']:.2f} on {v['sentences']} sentences"
                for q, v in rl.items()))
    specs = {m: read_jsonl(out / f"swap_specs_{m}.jsonl") for m in "TSD" if (out / f"swap_specs_{m}.jsonl").exists()}
    checks = {}
    for m in "TSD":
        c = P.step_check_score(r, m)
        if c["articles"]:
            c["sample"] = len(specs.get(m, []))
            checks[m] = c
    if checks:
        parts.append("**Table C. Explanation faithfulness (E3.3)**\n\n" + T.table_c(checks))
    judge = {c: P.step_judge_score(r, c) for c in P.COMPARISONS}
    judge = {c: j for c, j in judge.items() if j["pairs"]}
    if judge:
        parts.append("**Table D. Quality preservation (E4.3)**\n\n" + T.table_d(judge))
    e = {}
    p = out / "training" / "sft_log.json"
    if p.exists():
        s = read_json(p)
        n = s["train"]["teacher_summaries"] + s["val"]["teacher_summaries"]
        t = s["train"]["with_valid_tag"] + s["val"]["with_valid_tag"]
        e["teacher_summaries"] = f"{n:,} ({s['train']['teacher_summaries']:,} + {s['val']['teacher_summaries']:,})"
        e["teacher_tagged"] = f"{100*t/n:.1f}% ({t:,} of {n:,})" if n else ""
    p = out / "training" / "dpo_log.json"
    if p.exists():
        d = read_json(p)["train"]
        arts = d["pairs"] + d["ties_dropped"]
        e["dpo_pairs"] = f"{d['pairs']:,} of {arts:,} training articles"
        e["dpo_ties"] = f"{d['ties_dropped']:,} ({100*d['ties_dropped']/arts:.1f}%)" if arts else ""
    for name, keyname in (("student/selection.json", "student"), ("dpo/selection.json", "dpo")):
        sel = out.parent / "adapters" / name
        if sel.exists():
            e[keyname] = json.dumps(read_json(sel))
    p = out / "training" / "training_log.json"
    if p.exists():
        e.update(read_json(p))
    if e:
        parts.append("**Table E. Training log (T1 to T3)**\n\n" + T.table_e(e))
    if tb:
        parts.append("**Table F. Citation counts by model**\n\n" + T.table_f(tb, specs))
    text = "\n\n".join(parts)
    (out / "tables.md").write_text(text + "\n", encoding="utf-8")
    return text


if __name__ == "__main__":
    main()
