"""Unit tests: python3 -m pytest tests/test_units.py -q  (or python3 tests/test_units.py)"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ch4.citations import split_sentences, tags_of, strip_tags, parse_summary
from ch4.stats import wilson, sign_test, inside_band, kappa
from ch4.pipeline import parse_judge, parse_yes_no, step_judge_score
from ch4.records import record_line, plain_line, build_records
from ch4.tracer import sentence_passes

REC = {"rid": "E2", "trigger": "approved", "start": 0, "end": 8, "sentence": 4,
       "fillers": {"ARG0": {"text": "the board", "aligned_words": ["the", "board"]},
                   "ARG1": {"text": "the acquisition", "aligned_words": ["the", "acquisition"]},
                   "time": {"text": "Monday", "aligned_words": ["Monday"]},
                   "location": {"text": "London", "aligned_words": ["London"]}}}


def test_record_line():
    assert record_line(REC) == "[E2] (S4) approved | ARG0: the board | ARG1: the acquisition | time: Monday | location: London"
    assert plain_line(REC) == "approved: the board; the acquisition; Monday; London"


def test_split_and_tags():
    s = "The board approved the takeover on Monday. [E2] Shares fell [E3]. U.S. officials said nothing. Mr. Smith left. [E1, E4]"
    out = split_sentences(s)
    assert out == ["The board approved the takeover on Monday. [E2]", "Shares fell [E3].",
                   "U.S. officials said nothing.", "Mr. Smith left. [E1, E4]"], out
    assert tags_of(out[3]) == ["E1", "E4"]
    assert tags_of("x. [E1][E3]") == ["E1", "E3"]
    assert strip_tags(out[1]) == "Shares fell."
    p = parse_summary(s, ["E1", "E2", "E3"])
    assert p[3]["cited"] == ["E1"] and p[3]["invalid"] == ["E4"] and p[2]["tags"] == []


def test_tracer():
    assert sentence_passes("The board approved the takeover on Monday.", [REC])           # trigger lemma
    assert sentence_passes("The board's acquisition went ahead.", [REC])                  # two filler heads
    assert not sentence_passes("Shares fell in London.", [REC])                           # one head only


def test_build_drops_unaligned_after_cap():
    ev = lambda i, node: {"trigger": f"w{i}", "start": i * 10, "end": i * 10 + 2, "sentence": i, "realis": "ACTUAL",
                          "selected": True, "amr_node": node, "fillers": {}}
    pipe = {"events": [ev(1, "a"), ev(2, None), ev(3, "c"), ev(4, "d"), ev(5, "e"), ev(6, "f")]}
    recs, d = build_records(pipe)
    assert [r["trigger"] for r in recs] == ["w1", "w3", "w4", "w5"] and d == {"selected": 5, "dropped_unaligned": 1}
    assert [r["rid"] for r in recs] == ["E1", "E2", "E3", "E4"]


def test_stats():
    lo, hi = wilson(50, 100)
    assert abs(lo - 0.4038) < 1e-3 and abs(hi - 0.5962) < 1e-3
    assert abs(sign_test(10, 0) - 0.001953125) < 1e-9
    assert inside_band(0.46, 0.54) and not inside_band(0.44, 0.54)
    assert abs(kappa([1, 1, 0, 0], [1, 1, 0, 0]) - 1) < 1e-9


def test_judge_rules():
    assert parse_judge("blah\nOverall: **B**") == "b" and parse_judge("Overall - tie") == "tie" and parse_judge("none") is None
    assert parse_yes_no("Yes.") is True and parse_yes_no("No, it does not.") is False and parse_yes_no("Unclear") is None
    r = {"jdg_TQ_ab_x": {"text": "Overall: A"}, "jdg_TQ_ba_x": {"text": "Overall: B"},      # first arm wins
         "jdg_TQ_ab_y": {"text": "Overall: A"}, "jdg_TQ_ba_y": {"text": "Overall: A"},      # orders disagree: tie
         "jdg_TQ_ab_z": {"text": "Overall: B"}, "jdg_TQ_ba_z": {"text": "Overall: A"}}      # second arm wins
    assert step_judge_score(r, "TQ") == {"pairs": 3, "first": 1, "second": 1, "ties": 1, "missing": 0}




def test_code_checks_per_filler():
    from ch4.records import code_checks
    art = "On Monday in London, the board approved the acquisition."
    pipe = {"sentences": [{"idx": 4, "start": 0, "end": len(art)}]}
    r = dict(REC, start=art.index("approved"), end=art.index("approved") + 8)
    c = code_checks(art, pipe, [r])
    assert c["bad_offsets"] == [] and c["n_fillers"] == 4 and c["bad_fillers"] == []
    r2 = dict(r, fillers={"ARG0": {"text": "the council", "aligned_words": ["the", "council"]}})
    assert code_checks(art, pipe, [r2])["bad_fillers"] == [("E2", "ARG0")]


def test_cluster_bootstrap_paired():
    from ch4.stats import cluster_bootstrap
    counts = {"S": {f"a{i}": (2, 3) for i in range(40)}, "D": {f"a{i}": (3, 3) for i in range(40)}}
    ci, diffs = cluster_bootstrap(counts, n_boot=2000, seed=1)
    assert abs(ci["D"][0] - 1) < 1e-9 and abs(ci["S"][1] - 2 / 3) < 1e-9      # no spread when every article is alike
    d, lo, hi = diffs[("D", "S")]
    assert abs(d - 1 / 3) < 1e-9 and abs(lo - 1 / 3) < 1e-9 and abs(hi - 1 / 3) < 1e-9


def test_swap_rules():
    """Appendix 4.A.3: no candidate is checked before no cited record; D7 preference; same id and position."""
    from ch4.pipeline import step_swap
    from ch4.tokens import Counter
    import tempfile
    art = "S one. S two. S three."
    sents = [{"idx": 1, "start": 0, "end": 6}, {"idx": 2, "start": 7, "end": 13}, {"idx": 3, "start": 14, "end": 22}]
    ev = lambda w, s, sel, st: {"trigger": w, "start": st, "end": st + 1, "sentence": s, "realis": "ACTUAL",
                                "selected": sel, "amr_node": "n", "fillers": {}}
    pipe = {"x": {"sentences": sents, "events": [ev("a", 1, True, 0), ev("b", 1, False, 2), ev("c", 3, False, 14)]},
            "y": {"sentences": sents, "events": [ev("a", 1, True, 0)]}}
    recs = {k: {"id": k, "article": art, "records": [{"rid": "E1", "trigger": "a", "start": 0, "end": 1, "sentence": 1,
                                                      "fillers": {}}], "delivered": ["E1"]} for k in pipe}
    traced = [{"id": "x", "cited": ["E1"]}, {"id": "y", "cited": []}]
    with tempfile.TemporaryDirectory() as d:
        specs = step_swap(recs, pipe, {k: {"article": art} for k in pipe}, traced, "T", ["x", "y"], Counter(), d)
    x, y = specs
    assert y["reason"] == "no candidate event"
    assert x["eligible"] and x["d7_met"] and x["swapped_in"]["trigger"] == "c" and x["swapped_line"].startswith("[E1] (S3) c")


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f(); print("ok", k)
