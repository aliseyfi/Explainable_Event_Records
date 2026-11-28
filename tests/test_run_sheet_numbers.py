"""The statistics code must reproduce the figures already in the Plan and run sheet (25 November).
Counts in, run-sheet figures out. python3 tests/test_run_sheet_numbers.py"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ch4.stats import wilson, sign_test, inside_band, ties_as_half
from ch4.stats import test_vs_half as binom_vs_half


def ci(k, n):
    lo, hi = wilson(k, n)
    return round(100 * lo, 1), round(100 * hi, 1)


def test_table_a():
    assert ci(104, 117) == (81.9, 93.4) and ci(74, 92) == (71.2, 87.3) and ci(89, 108) == (74.2, 88.4)
    assert ci(34, 49) == (55.5, 80.5) and ci(25, 37) == (51.5, 80.4) and ci(222, 286) == (72.4, 82.1)


def test_table_b_reference_wilson():
    assert ci(105, 134) == (70.6, 84.5) and ci(88, 125) == (61.9, 77.7) and ci(93, 127) == (64.9, 80.2)


def test_table_c():
    rows = {"T": (486, 360, 58, 310, 8, 9.1e-81), "S": (472, 311, 47, 273, 9, 7.3e-69), "D": (485, 345, 49, 303, 7, 5.0e-80)}
    expect = {"T": ((70.0, 77.8), (9.3, 15.1)), "S": ((61.5, 70.0), (7.6, 13.0)), "D": ((66.9, 75.0), (7.7, 13.1))}
    for m, (n, new, orig, only_new, only_orig, p) in rows.items():
        assert (ci(new, n), ci(orig, n)) == expect[m], m
        assert new - only_new == orig - only_orig                   # "both", counted two ways
        assert abs(sign_test(only_new, only_orig) / p - 1) < 0.02, (m, sign_test(only_new, only_orig))


def test_table_d():
    for first, second, ties, rate, band, inside, half, p in [(362, 378, 260, 48.9, (45.3, 52.5), True, 49.2, 0.58),
                                                             (366, 404, 230, 47.5, (44.0, 51.1), False, 48.1, 0.18)]:
        n = first + second
        lo, hi = wilson(first, n)
        assert round(100 * first / n, 1) == rate and ci(first, n) == band and inside_band(lo, hi) == inside
        assert round(100 * ties_as_half(first, ties, n + ties), 1) == half
        assert round(binom_vs_half(first, n), 2) == p


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f(); print("ok", k)
