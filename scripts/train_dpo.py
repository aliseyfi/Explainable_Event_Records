"""T3: DPO from the student adapter on tracer-ranked pairs.

    python scripts/train_dpo.py --student adapters/student --train runs/training/dpo_train.jsonl \
        --val runs/training/dpo_val.jsonl --out adapters/dpo

The student adapter is merged into the base first (written to adapters/student_merged). A new LoRA adapter is
trained on top, so the reference policy (the merged model with the new adapter switched off) is the student,
as Section 4.4 says. Run sheet (Table E): beta = 0.1, 2 epochs, batch 4 (3,160 pairs give 1,580 steps).
A checkpoint is saved every --save-steps; scripts/select_dpo_checkpoint.py then keeps the one with the highest
tracer rate on the validation articles (Section 4.4). The learning rate is not stated in the chapter: record
the one you use in Table E.
Written against TRL >= 0.19.
"""
import argparse, json, sys
from pathlib import Path

import torch
from datasets import Dataset
from peft import LoraConfig, PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import DPOConfig, DPOTrainer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ch4.config import LORA, STUDENT_BASE


def load(path):
    rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    return Dataset.from_list([{"prompt": [{"role": "user", "content": r["prompt"]}],
                               "chosen": [{"role": "assistant", "content": r["chosen"]}],
                               "rejected": [{"role": "assistant", "content": r["rejected"]}]} for r in rows])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--student", required=True); ap.add_argument("--train", required=True); ap.add_argument("--val", required=True)
    ap.add_argument("--out", default="adapters/dpo"); ap.add_argument("--merged", default="adapters/student_merged")
    ap.add_argument("--base", default=STUDENT_BASE)
    ap.add_argument("--beta", type=float, default=0.1); ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--epochs", type=float, default=2.0); ap.add_argument("--save-steps", type=int, default=100)
    ap.add_argument("--seed", type=int, default=20261125)
    a = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(a.base)
    if not Path(a.merged, "config.json").exists():
        base = AutoModelForCausalLM.from_pretrained(a.base, torch_dtype=torch.bfloat16)
        PeftModel.from_pretrained(base, a.student).merge_and_unload().save_pretrained(a.merged)
        tok.save_pretrained(a.merged)
    model = AutoModelForCausalLM.from_pretrained(a.merged, torch_dtype=torch.bfloat16)

    args = DPOConfig(output_dir=a.out, beta=a.beta, learning_rate=a.lr, num_train_epochs=a.epochs,
                     per_device_train_batch_size=4, gradient_accumulation_steps=1,
                     eval_strategy="steps", eval_steps=a.save_steps, save_strategy="steps", save_steps=a.save_steps,
                     save_total_limit=None, bf16=True, max_length=4096, logging_steps=20, seed=a.seed, report_to="none")
    tr = DPOTrainer(model=model, ref_model=None, args=args, train_dataset=load(a.train), eval_dataset=load(a.val),
                    processing_class=tok, peft_config=LoraConfig(task_type="CAUSAL_LM", **LORA))
    tr.train()
    tr.save_model(a.out)
    log = {"beta": a.beta, "lr": a.lr, "epochs": a.epochs, "batch": 4, "global_steps": tr.state.global_step,
           "checkpoints": sorted(str(p) for p in Path(a.out).glob("checkpoint-*"))}
    Path(a.out, "training.json").write_text(json.dumps(log, indent=1))
    print(log, "\nNext: python scripts/select_dpo_checkpoint.py --dpo-dir", a.out)


if __name__ == "__main__":
    main()
