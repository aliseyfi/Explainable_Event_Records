"""TEST ONLY: fill the checker sheets with random answers so the merge and Tables A and B can be exercised."""
import csv, random, sys
from pathlib import Path

rng = random.Random(3)
d = Path(sys.argv[1])
for name, cols in [("evidence_sheet.csv", ["correct"]), ("grounding_sheet.csv", ["event_stating", "supported"]),
                   ("relabel_sheet.csv", ["event_stating", "supported"])]:
    rows = list(csv.DictReader(open(d / name)))
    for r in rows:
        for c in cols:
            r[c] = rng.choice(["yes", "yes", "yes", "no"])
        r["reason"] = "test"
    w = csv.DictWriter(open(d / name, "w", newline=""), fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)
