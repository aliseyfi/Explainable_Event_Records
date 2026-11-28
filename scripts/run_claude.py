"""Send a request file to Claude Opus 5.5 through the Message Batches API and write the responses.

    python scripts/run_claude.py runs/requests/judge_TQ.jsonl runs/responses/judge_TQ.jsonl
    python scripts/run_claude.py runs/requests/check_T.jsonl runs/responses/check_T.jsonl --max-tokens 4096

Used for the judge (E4.3) and the yes-or-no checks (E3.3), as in Chapter 3. Credentials: ANTHROPIC_API_KEY
or an `ant auth login` profile. Batches cost half the standard price; most finish within an hour.
Match --effort to what the Chapter 3 judge used (Claude Opus 5.5 defaults to "medium").
Requests already answered in the output file are skipped, so the script can be re-run after a failure.
"""
import argparse
import json
import time
from pathlib import Path

import anthropic
from anthropic.types.message_create_params import MessageCreateParamsNonStreaming
from anthropic.types.messages.batch_create_params import Request

MODEL = "claude-opus-5-5"
CHUNK = 10000


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("requests"); ap.add_argument("responses")
    ap.add_argument("--max-tokens", type=int, default=16000)
    ap.add_argument("--effort", default="medium", choices=["low", "medium", "high", "xhigh", "max"])
    ap.add_argument("--poll", type=int, default=60)
    a = ap.parse_args()

    reqs = [json.loads(l) for l in open(a.requests, encoding="utf-8") if l.strip()]
    out = Path(a.responses); out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        done = {json.loads(l)["custom_id"] for l in open(out, encoding="utf-8") if l.strip()}
    todo = [r for r in reqs if r["custom_id"] not in done]
    print(f"{len(reqs)} requests, {len(done)} already answered, {len(todo)} to send")

    client = anthropic.Anthropic()
    for i in range(0, len(todo), CHUNK):
        chunk = todo[i:i + CHUNK]
        batch = client.messages.batches.create(requests=[
            Request(custom_id=r["custom_id"], params=MessageCreateParamsNonStreaming(
                model=MODEL, max_tokens=a.max_tokens, output_config={"effort": a.effort},
                messages=[{"role": "user", "content": r["prompt"]}]))
            for r in chunk])
        print(f"batch {batch.id}: {len(chunk)} requests")
        while True:
            batch = client.messages.batches.retrieve(batch.id)
            if batch.processing_status == "ended":
                break
            print(f"  {batch.processing_status}, processing {batch.request_counts.processing}")
            time.sleep(a.poll)
        n_ok = n_bad = 0
        with open(out, "a", encoding="utf-8") as f:
            for res in client.messages.batches.results(batch.id):
                if res.result.type != "succeeded":
                    n_bad += 1
                    print(f"  {res.custom_id}: {res.result.type} (re-run the script to retry)")
                    continue
                msg = res.result.message
                text = "".join(b.text for b in msg.content if b.type == "text")
                if msg.stop_reason == "refusal":
                    text = ""  # parsed as missing, reported in the tables
                f.write(json.dumps({"custom_id": res.custom_id, "text": text, "stop_reason": msg.stop_reason}) + "\n")
                n_ok += 1
        print(f"  written {n_ok}, not succeeded {n_bad}")


if __name__ == "__main__":
    main()
