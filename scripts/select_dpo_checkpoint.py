"""Keep the DPO checkpoint with the highest tracer rate on the validation articles (Section 4.4).

    python -m ch4.cli summarize --split val --model D          # writes runs/requests/sum_D_rec_val.jsonl
    python scripts/select_dpo_checkpoint.py --dpo-dir adapters/dpo --merged adapters/student_merged

Each checkpoint writes greedy summaries of the 500 validation articles with vLLM; the code tracer scores them
(share of tracer-passed sentences, as for the DPO pairs); the best checkpoint is copied to <dpo-dir>/best and
written to <dpo-dir>/selection.json for Table E.
"""
import argparse, json, shutil, sys
from pathlib import Path

from vllm import LLM, SamplingParams
from vllm.lora.request import LoRARequest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ch4.pipeline import load_records, trace_one


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dpo-dir", default="adapters/dpo"); ap.add_argument("--merged", default="adapters/student_merged")
    ap.add_argument("--out", default="runs"); ap.add_argument("--max-tokens", type=int, default=400)
    a = ap.parse_args()
    recs = load_records(a.out, "val")
    reqs = [json.loads(l) for l in open(Path(a.out) / "requests" / "sum_D_rec_val.jsonl", encoding="utf-8")]
    ckpts = sorted(Path(a.dpo_dir).glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[1]))
    llm = LLM(model=a.merged, enable_lora=True, max_lora_rank=16, max_model_len=4096, seed=20261125)
    params = SamplingParams(temperature=0.0, max_tokens=a.max_tokens)
    scores = {}
    for i, ck in enumerate(ckpts, 1):
        outs = llm.chat([[{"role": "user", "content": r["prompt"]}] for r in reqs], params,
                        lora_request=LoRARequest(ck.name, i, str(ck)))
        rates = [trace_one(recs[r["custom_id"].split("_")[3]], o.outputs[0].text)["tracer_rate"] for r, o in zip(reqs, outs)]
        scores[ck.name] = sum(rates) / len(rates)
        print(f"{ck.name}: validation tracer rate {scores[ck.name]:.4f}")
    best = max(scores, key=scores.get)
    shutil.copytree(Path(a.dpo_dir) / best, Path(a.dpo_dir) / "best", dirs_exist_ok=True)
    train = json.loads((Path(a.dpo_dir) / "training.json").read_text()) if (Path(a.dpo_dir) / "training.json").exists() else {}
    sel = {**{k: train.get(k) for k in ("beta", "lr", "epochs", "batch", "global_steps")},
           "chosen": best, "chosen_step": int(best.split("-")[1]), "validation_tracer_rate": scores[best], "all": scores}
    (Path(a.dpo_dir) / "selection.json").write_text(json.dumps(sel, indent=1))
    print("chosen:", best)


if __name__ == "__main__":
    main()
