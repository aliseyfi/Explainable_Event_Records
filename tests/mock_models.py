"""TEST ONLY. Stand-in models that answer request files, so every step can be exercised without API calls.

    python tests/mock_models.py <requests.jsonl> <responses.jsonl>

Summaries restate the records with tags (some tags left off or wrong, to exercise the parser); checks answer
yes when the event word appears in the summary; the judge answers at random. The numbers mean nothing.
"""
import json, random, re, sys, zlib

REC = re.compile(r"^\[(E\d+)\] \(S\d+\) (\S+)(.*)$", re.M)


def summarize(prompt, rng):
    block = prompt.rsplit("\nRecords:\n", 1)[-1] if "\nRecords:\n" in prompt else ""
    recs = REC.findall(block)
    if not recs:  # plain-line prompt
        lines = [l for l in prompt.split("Notes:")[-1].splitlines() if ":" in l]
        return " ".join(f"Officials said they {l.split(':')[0]} as reported." for l in lines[:4]) or "Nothing happened."
    out = []
    for rid, trig, rest in recs:
        arg0 = re.search(r"ARG0: ([^|]+)", rest)
        arg1 = re.search(r"ARG1: ([^|]+)", rest)
        s = f"{(arg0.group(1).strip() if arg0 else 'Someone').capitalize()} {trig} {(arg1.group(1).strip() if arg1 else '')}".strip() + "."
        u = rng.random()
        tag = "" if u < 0.1 else f" [E{int(rid[1:]) + 9}]" if u < 0.15 else f" [{rid}]"
        out.append(s + tag)
    out.append("The story drew wide attention.")
    return " ".join(out)


def main():
    src, dst = sys.argv[1], sys.argv[2]
    with open(src) as f, open(dst, "w") as g:
        for l in f:
            r = json.loads(l)
            rng = random.Random(zlib.crc32(r["custom_id"].encode()))
            c, p = r["custom_id"], r["prompt"]
            if c.startswith(("sum_", "swp_")):
                text = summarize(p, rng)
            elif c.startswith("chk_"):
                summ = p.split("Summary:")[1].split("Event:")[0].lower()
                word = p.split("Event:")[1].strip().split()[0].lower()
                text = "Yes" if word in summ else "No"
            elif c.startswith("jdg_"):
                text = "Reasoning...\nOverall: " + rng.choice(["A", "B", "A", "B", "Tie"])
            else:
                raise ValueError(c)
            g.write(json.dumps({"custom_id": c, "text": text}) + "\n")


if __name__ == "__main__":
    main()
