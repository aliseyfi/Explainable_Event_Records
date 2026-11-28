"""The steps of the Chapter 4 run sheet. Every model call is written as a request file (JSONL of
{custom_id, prompt, ...}) and read back as a response file (JSONL of {custom_id, text}).

custom_id = <task>_<model>_<cond>_<article id>[_<suffix>]; models: T teacher, S student, D student + DPO.
"""
import random
import re
from pathlib import Path

from . import config as C
from .io import read_jsonl, write_jsonl, responses_by_id
from .records import (build_records, fit_under_cap, record_block, plain_block, record_line, code_checks,
                      sentence_text, _fillers)
from .citations import parse_summary, strip_tags
from .tracer import score_summary

PROMPTS = Path(__file__).parent / "prompts"
MODELS = {"T": "teacher", "S": "student", "D": "student + DPO"}


def template(name):
    return (PROMPTS / f"{name}.txt").read_text(encoding="utf-8")


def cid(*parts):
    return "_".join(str(p) for p in parts)


def sample_ids(ids, n, salt):
    ids = sorted(ids)
    rng = random.Random(f"{C.SEED}-{salt}")
    return sorted(rng.sample(ids, min(n, len(ids))))


# ---------- 1. records ----------

def step_build(articles, pipeline, split, counter, out_dir):
    rows = []
    stats = {"articles": 0, "selected": 0, "dropped_unaligned": 0, "records": 0, "delivered": 0,
             "bad_offsets": 0, "bad_fillers": 0, "fillers": 0, "roles": {r: 0 for r in C.ROLES}}
    for aid, pipe in sorted(pipeline.items()):
        if aid not in articles:
            continue
        art = articles[aid]["article"]
        recs, d = build_records(pipe)
        chk = code_checks(art, pipe, recs)
        delivered = fit_under_cap(recs, counter)
        rows.append({"id": aid, "article": counter.truncate(art, C.ARTICLE_CAP_TOKENS), "records": recs,
                     "delivered": [r["rid"] for r in delivered], "selected": d["selected"],
                     "dropped_unaligned": d["dropped_unaligned"], "checks": chk})
        stats["articles"] += 1
        stats["selected"] += d["selected"]; stats["dropped_unaligned"] += d["dropped_unaligned"]
        stats["records"] += len(recs); stats["delivered"] += len(delivered)
        stats["bad_offsets"] += len(chk["bad_offsets"]); stats["bad_fillers"] += len(chk["bad_fillers"])
        stats["fillers"] += chk["n_fillers"]
        for k, v in chk["roles"].items():
            stats["roles"][k] += v
    write_jsonl(Path(out_dir) / f"records_{split}.jsonl", rows)
    return stats


def load_records(out_dir, split):
    return {r["id"]: r for r in read_jsonl(Path(out_dir) / f"records_{split}.jsonl")}


def delivered_records(row):
    keep = set(row["delivered"])
    return [r for r in row["records"] if r["rid"] in keep]


# ---------- 2. summarization requests ----------

def summarize_prompt(row, cond, recs=None):
    recs = delivered_records(row) if recs is None else recs
    if cond == "rec":
        return template("record_summarize").format(article=row["article"], records=record_block(recs))
    if cond == "plain":
        return template("plain_summarize").format(article=row["article"], block=plain_block(recs))
    raise ValueError(cond)


def step_summarize_requests(recs, model, cond, ids, out_path, n_samples=1):
    rows = []
    for aid in ids:
        p = summarize_prompt(recs[aid], cond)
        for k in range(1, n_samples + 1):
            suffix = [k] if n_samples > 1 else []
            rows.append({"custom_id": cid("sum", model, cond, aid, *suffix), "prompt": p})
    write_jsonl(out_path, rows)
    return len(rows)


# ---------- 3. trace summaries (grounding by code, Table F) ----------

def trace_one(row, text):
    recs = delivered_records(row)
    parsed = parse_summary(text, [r["rid"] for r in recs])
    rate = score_summary(parsed, recs)
    return {"sentences": parsed, "tracer_rate": rate,
            "has_valid_tag": any(s["cited"] for s in parsed),
            "tags": sum(len(s["tags"]) for s in parsed),
            "invalid_tags": sum(len(s["invalid"]) for s in parsed),
            "cited": sorted({t for s in parsed for t in s["cited"]}, key=lambda x: int(x[1:]))}


def step_trace(recs, responses, model, cond, out_path):
    out = []
    for c, r in responses.items():
        task, m, cd, aid = c.split("_")[:4]
        if task != "sum" or m != model or cd != cond or aid not in recs:
            continue
        t = trace_one(recs[aid], r["text"])
        out.append({"id": aid, "custom_id": c, "summary": r["text"], **t})
    write_jsonl(out_path, out)
    return out


# ---------- 4. swap test (E3.3) ----------

def _candidates(row, pipe):
    """Unselected ACTUAL events with an aligned AMR node, inside the article prefix."""
    sel = [e for e in pipe["events"] if e.get("selected")]
    sel_spans = {(e["start"], e["end"]) for e in sel}
    sel_sents = {e["sentence"] for e in sel}
    limit = len(row["article"])
    cands = [e for e in pipe["events"] if e.get("realis") == "ACTUAL" and not e.get("selected")
             and e.get("amr_node") and (e["start"], e["end"]) not in sel_spans and e["end"] <= limit]
    return cands, sel_sents


def event_description(rec, sentence):
    roles = "; ".join(f"{k}: {v['text']}" for k, v in rec["fillers"].items())
    d = rec["trigger"] + (f" ({roles})" if roles else "")
    return f'{d}\nArticle sentence: "{sentence.strip()}"'


def step_swap(recs, pipeline, articles, traced, model, ids, counter, out_dir):
    """Swap procedure of Appendix 4.A.3, for one model on the fixed 500-article sample.

    Keep an article if it has at least one candidate event and its summary cites at least one record.
    Pick at random one cited record; pick the swapped-in event at random from the candidates, from a sentence
    that holds no selected event where such a candidate exists (D7); write it as a record line under the same
    identifier and in the same position; leave the other records and the article unchanged.
    The block is not re-cut to the cap after the swap; specs record whether it went over (over_cap)."""
    traced = {t["id"]: t for t in traced}
    specs, reqs = [], []
    for aid in ids:
        row, t = recs[aid], traced.get(aid)
        spec = {"id": aid, "model": model, "eligible": False}
        cands, sel_sents = _candidates(row, pipeline[aid])
        if not cands:
            spec["reason"] = "no candidate event"; specs.append(spec); continue
        if t is None or not t["cited"]:
            spec["reason"] = "no cited record"; specs.append(spec); continue
        rng = random.Random(f"{C.SEED}-swap-{model}-{aid}")
        target = rng.choice(t["cited"])
        pref = [e for e in cands if e["sentence"] not in sel_sents]
        e = rng.choice(pref or cands)
        base = delivered_records(row)
        new = {"rid": target, "trigger": e["trigger"], "start": e["start"], "end": e["end"],
               "sentence": e["sentence"], "fillers": _fillers(e)}
        swapped = [new if r["rid"] == target else r for r in base]
        sent = sentence_text(articles[aid]["article"], pipeline[aid], e["sentence"])
        spec.update(eligible=True, target=target, d7_met=bool(pref), swapped_in=new, swapped_line=record_line(new),
                    original_line=record_line(next(r for r in base if r["rid"] == target)), event_sentence=sent,
                    over_cap=counter.count(record_block(swapped) + "\n") > C.BLOCK_CAP_TOKENS)
        specs.append(spec)
        reqs.append({"custom_id": cid("swp", model, "rec", aid), "prompt": summarize_prompt(row, "rec", swapped)})
    write_jsonl(Path(out_dir) / f"swap_specs_{model}.jsonl", specs)
    write_jsonl(Path(out_dir) / "requests" / f"swap_{model}.jsonl", reqs)
    return specs


# ---------- 5. yes-or-no checks for the swap ----------

def step_check_requests(specs, traced, swapped_responses, model, out_path):
    traced = {t["id"]: t for t in traced}
    tmpl = template("event_check")
    rows = []
    for s in specs:
        if not s["eligible"]:
            continue
        aid = s["id"]
        new = swapped_responses.get(cid("swp", model, "rec", aid))
        if new is None:
            continue
        ev = event_description(s["swapped_in"], s.get("event_sentence", ""))
        rows.append({"custom_id": cid("chk", model, "new", aid),
                     "prompt": tmpl.format(summary=strip_tags(new["text"]), event=ev)})
        rows.append({"custom_id": cid("chk", model, "orig", aid),
                     "prompt": tmpl.format(summary=strip_tags(traced[aid]["summary"]), event=ev)})
    write_jsonl(out_path, rows)
    return len(rows)


def parse_yes_no(text):
    t = text.strip().lower()
    if t.startswith("yes"):
        return True
    if t.startswith("no"):
        return False
    last = t.split()[-1].strip(".!*") if t.split() else ""
    return True if last == "yes" else False if last == "no" else None


def step_check_score(check_responses, model):
    """Paired swap results: swapped-in event stated after the swap (new) and in the original summary (orig)."""
    res = {}
    for c, r in check_responses.items():
        task, m, which, aid = c.split("_")[:4]
        if task == "chk" and m == model:
            res.setdefault(aid, {})[which] = parse_yes_no(r["text"])
    pairs = [(v["new"], v["orig"]) for v in res.values() if v.get("new") is not None and v.get("orig") is not None]
    return {"articles": len(pairs), "new_yes": sum(a for a, _ in pairs), "orig_yes": sum(b for _, b in pairs),
            "only_new": sum(a and not b for a, b in pairs), "only_orig": sum(b and not a for a, b in pairs),
            "both": sum(a and b for a, b in pairs), "neither": sum(not a and not b for a, b in pairs),
            "unparsed": sum(1 for v in res.values() if None in (v.get("new"), v.get("orig")))}


# ---------- 6. judge (E4.3) ----------

COMPARISONS = {  # code: (first arm, second arm) as (model, cond); preference is for the first arm
    "TQ": (("T", "rec"), ("T", "plain")),   # teacher: record against plain line
    "DQ": (("D", "rec"), ("S", "rec")),     # D5: student + DPO against student, both on records
}


def step_judge_requests(recs, summaries, comp, ids, out_path):
    """summaries: dict custom_id -> {text}. Both orders; tags removed so the judge sees the same kind of text."""
    (m1, c1), (m2, c2) = COMPARISONS[comp]
    tmpl = template("judge")
    rows = []
    for aid in ids:
        a = summaries.get(cid("sum", m1, c1, aid)); b = summaries.get(cid("sum", m2, c2, aid))
        if a is None or b is None:
            continue
        sa, sb = strip_tags(a["text"]), strip_tags(b["text"])
        art = recs[aid]["article"]
        rows.append({"custom_id": cid("jdg", comp, "ab", aid), "prompt": tmpl.format(article=art, summary_a=sa, summary_b=sb)})
        rows.append({"custom_id": cid("jdg", comp, "ba", aid), "prompt": tmpl.format(article=art, summary_a=sb, summary_b=sa)})
    write_jsonl(out_path, rows)
    return len(rows)


JUDGE_PATTERN = re.compile(r"overall\s*[:\-]\s*\**\s*(a|b|tie)\b", re.I)


def parse_judge(text):
    m = JUDGE_PATTERN.findall(text)
    return m[-1].lower() if m else None


def step_judge_score(judge_responses, comp):
    """A preference counts only if both orders agree (Chapter 3 tie rule)."""
    res = {}
    for c, r in judge_responses.items():
        task, cp, order, aid = c.split("_")[:4]
        if task == "jdg" and cp == comp:
            res.setdefault(aid, {})[order] = parse_judge(r["text"])
    first = second = ties = missing = 0
    for v in res.values():
        ab, ba = v.get("ab"), v.get("ba")
        if ab is None or ba is None:
            missing += 1
        elif ab == "a" and ba == "b":
            first += 1
        elif ab == "b" and ba == "a":
            second += 1
        else:
            ties += 1
    return {"pairs": first + second + ties, "first": first, "second": second, "ties": ties, "missing": missing}


# ---------- 7. training data (T1 to T3) ----------

def step_sft_data(recs, responses, out_path, require_tag=False):
    rows, n, tagged = [], 0, 0
    for c, r in responses.items():
        task, m, cd, aid = c.split("_")[:4]
        if task != "sum" or m != "T" or cd != "rec" or aid not in recs:
            continue
        n += 1
        t = trace_one(recs[aid], r["text"])
        tagged += t["has_valid_tag"]
        if require_tag and not t["has_valid_tag"]:
            continue
        rows.append({"id": aid, "prompt": summarize_prompt(recs[aid], "rec"), "completion": r["text"].strip()})
    write_jsonl(out_path, rows)
    return {"teacher_summaries": n, "with_valid_tag": tagged, "written": len(rows)}


def step_dpo_pairs(recs, responses, out_path):
    """Two sampled student summaries per article (suffix _1, _2); the more traceable is chosen; ties dropped."""
    by_art = {}
    for c, r in responses.items():
        parts = c.split("_")
        if parts[0] != "sum" or parts[1] != "S" or len(parts) < 5:
            continue
        by_art.setdefault(parts[3], {})[parts[4]] = r["text"]
    rows, ties = [], 0
    for aid, s in sorted(by_art.items()):
        if len(s) < 2 or aid not in recs:
            continue
        (k1, t1), (k2, t2) = sorted(s.items())[:2]
        r1, r2 = trace_one(recs[aid], t1)["tracer_rate"], trace_one(recs[aid], t2)["tracer_rate"]
        if r1 == r2:
            ties += 1
            continue
        chosen, rejected = (t1, t2) if r1 > r2 else (t2, t1)
        rows.append({"id": aid, "prompt": summarize_prompt(recs[aid], "rec"), "chosen": chosen.strip(),
                     "rejected": rejected.strip(), "score_chosen": max(r1, r2), "score_rejected": min(r1, r2)})
    write_jsonl(out_path, rows)
    return {"pairs": len(rows), "ties_dropped": ties}
