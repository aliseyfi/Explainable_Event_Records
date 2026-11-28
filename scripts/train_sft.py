"""T2: LoRA student on the tagged teacher summaries, Chapter 3 configuration (Appendix B.6).

    python scripts/train_sft.py --train runs/training/sft_train.jsonl --val runs/training/sft_val.jsonl --out adapters/student

r = 16, alpha = 32, dropout 0.05 on q_proj and v_proj; 3 epochs, learning rate 2e-4, batch size 4.
The adapter of the epoch with the lowest validation loss is kept (load_best_model_at_end).
Written against TRL >= 0.19 (prompt-completion datasets, loss on the completion only).
"""
import argparse, json, sys
from pathlib import Path

from datasets import Dataset
from peft import LoraConfig
from transformers import AutoTokenizer
from trl import SFTConfig, SFTTrainer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ch4.config import LORA, SFT, STUDENT_BASE


def load(path):
    rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    return Dataset.from_list([{"prompt": [{"role": "user", "content": r["prompt"]}],
                               "completion": [{"role": "assistant", "content": r["completion"]}]} for r in rows])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True); ap.add_argument("--val", required=True)
    ap.add_argument("--out", default="adapters/student"); ap.add_argument("--base", default=STUDENT_BASE)
    ap.add_argument("--seed", type=int, default=20261125)
    a = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(a.base)
    args = SFTConfig(output_dir=a.out, **SFT, eval_strategy="epoch", save_strategy="epoch",
                     load_best_model_at_end=True, metric_for_best_model="eval_loss", greater_is_better=False,
                     bf16=True, max_length=4096, logging_steps=20, seed=a.seed, report_to="none")
    tr = SFTTrainer(model=a.base, args=args, train_dataset=load(a.train), eval_dataset=load(a.val),
                    processing_class=tok, peft_config=LoraConfig(task_type="CAUSAL_LM", **LORA))
    tr.train()
    tr.save_model(a.out)
    best = {"best_checkpoint": tr.state.best_model_checkpoint, "best_eval_loss": tr.state.best_metric,
            "global_steps": tr.state.global_step}
    Path(a.out, "selection.json").write_text(json.dumps(best, indent=1))
    print(best)


if __name__ == "__main__":
    main()
