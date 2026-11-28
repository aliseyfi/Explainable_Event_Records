"""Result Tables A to F of the run sheet, as Markdown, in the layout of the Plan and run sheet tab."""
from .stats import wilson, sign_test, inside_band, test_vs_half, ties_as_half
from .pipeline import COMPARISONS

NAMES = {"T": "Teacher", "S": "Student", "D": "Student + DPO"}
ARM = {("T", "rec"): "Teacher, record", ("T", "plain"): "Teacher, plain line",
       ("D", "rec"): "Student + DPO, record", ("S", "rec"): "Student, record"}


def _md(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(str(x) for x in r) + " |" for r in rows]
    return "\n".join(out)


def _pct(k, n, d=1):
    return f"{100*k/n:.{d}f}%" if n else ""


def _ci(k, n):
    if not n:
        return ""
    lo, hi = wilson(k, n)
    return f"[{100*lo:.1f}, {100*hi:.1f}]"


_SUP = str.maketrans("0123456789-", "⁰¹²³⁴⁵⁶⁷⁸⁹⁻")


def _p(p):
    """p as printed in the run sheet: three decimals, or "< 10⁻ⁿ" below 0.001."""
    if p != p:
        return ""
    if p >= 1e-3:
        return f"{p:.3f}"
    import math
    e = math.floor(math.log10(p)) + 1 if p > 0 else -300
    return "< 10" + str(e).translate(_SUP)


def table_a(evidence, sample, build):
    rows = [[name, n, k, _pct(k, n), _ci(k, n)] for name, (n, k) in evidence.items()]
    a = _md(["Field", "Checked", "Correct", "% correct", "95% interval"], rows)
    note = ""
    if sample.get("records"):
        shares = ", ".join(f"{r} {100*v:.0f}%" for r, v in sorted(sample["role_share"].items(), key=lambda x: -x[1]))
        note = (f"\n\nChecker sample: {sample['articles']} gold articles, {sample['records']} records "
                f"({sample['records']/sample['articles']:.1f} per article). Share of records with each role: {shares}.")
    sel, drop, n_art = build["selected"], build["dropped_unaligned"], build["articles"]
    rec = build["records"]
    b = _md(["Count from the code checks", "Value"], [
        [f"Records built for the {n_art:,} test articles",
         f"{rec:,} records, from {sel:,} selected events ({rec/n_art:.1f} per article)" if n_art else ""],
        ["Selected events with no AMR alignment (number and %)", f"{drop:,} of {sel:,} ({_pct(drop, sel)})"],
        ["Offsets that fail the code check", f"{build['bad_offsets']:,} of {rec:,} triggers ({_pct(build['bad_offsets'], rec)})"],
        ["Aligned words that fail the code check",
         f"{build['bad_fillers']:,} of {build['fillers']:,} fillers ({_pct(build['bad_fillers'], build['fillers'])})"],
        ["Records delivered per article under the 256-token cap, mean",
         f"{build['delivered']/n_art:.1f} ({rec/n_art:.1f} records per article are available before the cap)" if n_art else ""],
    ])
    return a + note + "\n\n" + b


def table_b(g, diffs):
    rows, derived = [], []
    for m in ("T", "S", "D"):
        if m not in g:
            continue
        o = g[m]
        ci = o.get("bootstrap_ci")
        rows.append([NAMES[m], o["summaries"], o["sentences"], o["event_stating"], o["with_tag"], o["supported"],
                     _pct(o["supported"], o["event_stating"]),
                     f"[{100*ci[0]:.1f}, {100*ci[1]:.1f}]" if ci else "",
                     f"{100*o['tracer_rate_all']:.0f}%", f"{100*o['agree']/o['agree_n']:.0f}%" if o["agree_n"] else ""])
        derived.append(f"{NAMES[m]}: sentence-level Wilson {_ci(o['supported'], o['event_stating'])}; "
                       f"event-stating sentences with a tag {_pct(o['with_tag'], o['event_stating'])}; "
                       f"tagged sentences that are supported {_pct(o['supported'], o['with_tag'])}; "
                       f"tracer rate on the {o['summaries']} labeled summaries {100*o['tracer_rate_labeled']:.1f}% "
                       f"(on all {o['tracer_n']:,}: {100*o['tracer_rate_all']:.1f}% of all sentences, "
                       f"{100*o['tracer_rate_tagged_all']:.1f}% of tagged sentences)")
    t = _md(["Summarizer", "Summaries labeled", "Sentences", "Event-stating", "With a tag", "Supported",
             "Grounding %", "95% interval, cluster bootstrap", "Tracer rate on all", "Tracer agrees with checker"], rows)
    notes = ["Grounding % is supported sentences over event-stating sentences. An event-stating sentence with no tag "
             "counts as not supported. Bootstrap: whole articles resampled, the same draw for all three models, "
             "10,000 resamples, percentile interval, seed 1."] + derived
    for (a, b), (d, lo, hi) in diffs.items():
        notes.append(f"Paired difference, {NAMES[a]} minus {NAMES[b]}: {100*d:+.1f} points [{100*lo:.1f}, {100*hi:.1f}].")
    return t + "\n\n" + "\n\n".join(notes)


def table_c(checks):
    rows, notes = [], []
    for m in ("T", "S", "D"):
        if m not in checks:
            continue
        c = checks[m]
        n = c["articles"]
        p = sign_test(c["only_new"], c["only_orig"])
        rows.append([NAMES[m], f"{n} of {c['sample']}" if c.get("sample") else n,
                     f"{c['new_yes']} ({_pct(c['new_yes'], n)}) {_ci(c['new_yes'], n)}",
                     f"{c['orig_yes']} ({_pct(c['orig_yes'], n)}) {_ci(c['orig_yes'], n)}",
                     c["only_new"], c["only_orig"], _p(p)])
        notes.append(f"{NAMES[m]}: stated in both {c['both']}, in neither {c['neither']}; "
                     f"gain over the base rate {100*(c['new_yes']-c['orig_yes'])/n:.1f} points; "
                     f"exact two-sided sign test p = {p:.2g}" + (f"; unparsed answers {c['unparsed']}" if c["unparsed"] else ""))
    t = _md(["Summarizer", "Articles swapped", "Swapped-in event stated after the swap", "Stated in the original summary",
             "Stated only after the swap", "Stated only in the original", "p"], rows)
    return t + "\n\nThe two \"only\" columns are the discordant pairs of the sign test. Brackets are Wilson 95% intervals.\n\n" + "\n\n".join(notes)


def table_d(judge):
    rows, notes = [], []
    for comp, (a1, a2) in COMPARISONS.items():
        if comp not in judge:
            continue
        j = judge[comp]
        n = j["first"] + j["second"]
        lo, hi = wilson(j["first"], n) if n else (float("nan"),) * 2
        rows.append([ARM[a1], ARM[a2], f"{j['pairs']:,}", j["first"], j["second"],
                     f"{j['ties']} ({_pct(j['ties'], j['pairs'])})", _pct(j["first"], n), _ci(j["first"], n),
                     ("Yes" if inside_band(lo, hi) else "No") if n else "",
                     _pct(ties_as_half(j["first"], j["ties"], j["pairs"]), 1)])
        notes.append(f"{ARM[a1]} vs {ARM[a2]}: exact two-sided test against 50%, p = {test_vs_half(j['first'], n):.2f}"
                     + (f"; {j['missing']} pairs missing an answer" if j["missing"] else ""))
    t = _md(["First arm", "Second arm", "Pairs", "First arm preferred", "Second arm preferred", "Ties",
             "Preference for first arm, % of non-ties", "95% interval", "Inside 45 to 55%", "Ties as half, % (sensitivity only)"], rows)
    return t + "\n\n\"Inside\" means the whole interval lies in the band.\n\n" + "\n\n".join(notes)


def table_e(log):
    keys = [("teacher_summaries", "Teacher summaries written, training and validation"),
            ("teacher_tagged", "Teacher summaries with at least one valid tag, %"),
            ("student", "Student: training steps and validation loss of the chosen adapter"),
            ("dpo_pairs", "DPO: pairs built"), ("dpo_ties", "DPO: pairs dropped as ties"),
            ("dpo", "DPO: β, training steps and chosen adapter")]
    return _md(["Item", "Value"], [[label, log.get(k, "")] for k, label in keys])


def table_f(traced, specs):
    rows, notes = [], []
    for m in ("T", "S", "D"):
        if m not in traced:
            continue
        t = traced[m]
        n = len(t)
        tagged = sum(x["has_valid_tag"] for x in t)
        tags = sum(x["tags"] for x in t)
        inval = sum(x["invalid_tags"] for x in t)
        sp = specs.get(m, [])
        el = [s for s in sp if s["eligible"]]
        why = {}
        for s in sp:
            if not s["eligible"]:
                why[s["reason"]] = why.get(s["reason"], 0) + 1
        d7 = sum(s["d7_met"] for s in el)
        rows.append([NAMES[m], f"{tagged:,} of {n:,} ({_pct(tagged, n)})", f"{inval} of {tags:,} tags ({_pct(inval, tags)})",
                     (f"{len(el)} of {len(sp)}" + (" (" + ", ".join(f"{v} {k}" for k, v in why.items()) + ")" if why else "")) if sp else "",
                     f"{d7} of {len(el)} ({_pct(d7, len(el), 0)})" if el else ""])
        over = sum(s.get("over_cap", False) for s in el)
        notes.append(f"{NAMES[m]}: tags per summary {tags/n:.1f}" + (f"; swapped blocks over the 256-token cap {over}" if over else ""))
    t = _md(["Summarizer", "Summaries with at least one tag", "Tags that name no given record",
             "Articles eligible for the swap", "Swaps taken from a sentence with no selected event"], rows)
    return t + "\n\n" + "\n\n".join(notes)
