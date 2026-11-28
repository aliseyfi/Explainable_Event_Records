"""Write Llama summaries for a request file with vLLM (student and student + DPO).

Student, test articles (greedy):
    python scripts/generate_llama.py runs/requests/sum_S_rec_test.jsonl runs/responses/sum_S_rec_test.jsonl \
        --base meta-llama/Llama-3.1-8B-Instruct --adapter adapters/student
Student, two samples per training article for the DPO pairs:
    python scripts/generate_llama.py runs/requests/sum_S_rec_train_x2.jsonl runs/responses/sum_S_rec_train_x2.jsonl \
        --base meta-llama/Llama-3.1-8B-Instruct --adapter adapters/student --temperature 1.0
Student + DPO (the DPO adapter sits on the merged student; best/ is the checkpoint chosen by select_dpo_checkpoint.py):
    python scripts/generate_llama.py runs/requests/sum_D_rec_test.jsonl runs/responses/sum_D_rec_test.jsonl \
        --base adapters/student_merged --adapter adapters/dpo/best
Swapped summaries: the same, with runs/requests/swap_S.jsonl or swap_D.jsonl.

The custom_id in the request says which model it is for; check you pass the matching adapter.
"""
import argparse
import json
import zlib
from pathlib import Path

from vllm import LLM, SamplingParams
from vllm.lora.request import LoRARequest


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("requests"); ap.add_argument("responses")
    ap.add_argument("--base", required=True); ap.add_argument("--adapter")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--top-p", type=float, default=1.0)
    ap.add_argument("--max-tokens", type=int, default=400)
    ap.add_argument("--seed", type=int, default=20261125)
    a = ap.parse_args()

    reqs = [json.loads(l) for l in open(a.requests, encoding="utf-8") if l.strip()]
    llm = LLM(model=a.base, enable_lora=bool(a.adapter), max_lora_rank=16, max_model_len=4096, seed=a.seed)
    lora = LoRARequest("adapter", 1, a.adapter) if a.adapter else None
    params = [SamplingParams(temperature=a.temperature, top_p=a.top_p, max_tokens=a.max_tokens,
                             seed=a.seed + zlib.crc32(r["custom_id"].encode()) % 100000) for r in reqs]
    convs = [[{"role": "user", "content": r["prompt"]}] for r in reqs]
    outs = llm.chat(convs, params, lora_request=lora)
    Path(a.responses).parent.mkdir(parents=True, exist_ok=True)
    with open(a.responses, "w", encoding="utf-8") as f:
        for r, o in zip(reqs, outs):
            f.write(json.dumps({"custom_id": r["custom_id"], "text": o.outputs[0].text.strip()}) + "\n")
    print(f"{len(reqs)} summaries -> {a.responses}")


if __name__ == "__main__":
    main()
