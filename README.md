# Chapter 4: explainable event records

Code for the experiments of Chapter 4 (*Explainable Event Records: Tracing LLM Summaries to Their Sources*):
evidence accuracy (E4.1), explanation grounding (E4.4), explanation faithfulness by swap (E3.3), quality
preservation (E4.3), and the training steps T1 to T3. It builds the records from the stored Chapter 3 pipeline
output, writes every model call as a request file, reads the answers back, and fills Tables A to F of the run sheet.

Model calls run outside this code's core: Claude Opus 5.5 (judge and yes-or-no checks) with `scripts/run_claude.py`,
the Llama student and student + DPO with `scripts/generate_llama.py`, and GPT-6.1 Sol with the Chapter 3 caller.

## Layout

```
ch4/            records, citation parsing, code tracer, swap, checks, judge, checker sheets, statistics, tables
ch4/prompts/    record_summarize.txt (Appendix 4.A.1, as used in the runs), plain_summarize.txt and judge.txt
                (to be replaced by the Chapter 3 text), event_check.txt (the Chapter 3 gold-event question)
scripts/        run_claude.py, generate_llama.py, train_sft.py, train_dpo.py, select_dpo_checkpoint.py
tests/          unit tests, a check against the run-sheet figures, and an end-to-end run on stand-in data
```

## Setup

```bash
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

The Llama steps also need `transformers`, `peft`, `trl` (>= 0.19), `datasets` and `vllm` on a GPU machine.

Before a real run:

1. **Pipeline output.** `ch4/records.py` documents the expected JSONL schema (triggers with offsets, REALIS
   labels, selection flags, sentence numbers, AMR alignment, fillers with aligned words). If the stored
   Chapter 3 output differs, adapt `load_pipeline` only.
2. **Chapter 3 prompts.** Replace `plain_summarize.txt` (EVT-TEXT instruction, Appendix A.4 of Chapter 3) and
   `judge.txt` (Appendix A.6). The judge's last line must read `Overall: A`, `Overall: B` or `Overall: Tie`,
   or change `JUDGE_PATTERN` in `ch4/pipeline.py`.
3. **Tokenizer.** Pass `--tokenizer hf:meta-llama/Llama-3.1-8B-Instruct` to every command that counts tokens
   (`build`, `swap`), so the 1,024-token article prefix and the 256-token record cap match Chapter 3.
   The default `approx` is for tests only.

## Run order

Run from the repository root; output goes to `runs/` (`--out` to change). Each request file
`runs/requests/<name>.jsonl` holds `{custom_id, prompt}`; put its answers in `runs/responses/<name>.jsonl` as
`{custom_id, text}`. Model codes: T teacher, S student, D student + DPO.

```bash
TOK="--tokenizer hf:meta-llama/Llama-3.1-8B-Instruct"

# 1. Records and code checks (1,000 test, 5,000 training, 500 validation articles)
python -m ch4.cli $TOK build --articles test.json --pipeline pipeline.jsonl --split test
python -m ch4.cli $TOK build --articles train.json --pipeline pipeline.jsonl --split train
python -m ch4.cli $TOK build --articles val.json --pipeline pipeline.jsonl --split val

# 2. Teacher on the test articles, record and plain-line arms (GPT-6.1 Sol)
python -m ch4.cli summarize --split test --model T --cond rec
python -m ch4.cli summarize --split test --model T --cond plain

# 3. T1: teacher on the training and validation articles
python -m ch4.cli summarize --split train --model T
python -m ch4.cli summarize --split val --model T

# 4. T2: student (Chapter 3 LoRA configuration; adapter chosen on validation loss)
python -m ch4.cli sft-data
python scripts/train_sft.py --train runs/training/sft_train.jsonl --val runs/training/sft_val.jsonl --out adapters/student

# 5. T3: DPO pairs from two student samples per article, DPO, checkpoint chosen on validation tracer rate
python -m ch4.cli summarize --split train --model S --samples 2
python -m ch4.cli summarize --split val --model S --samples 2
#    generate_llama.py ... --adapter adapters/student --temperature 1.0   (both files)
python -m ch4.cli dpo-pairs
python scripts/train_dpo.py --student adapters/student --train runs/training/dpo_train.jsonl --val runs/training/dpo_val.jsonl
python -m ch4.cli summarize --split val --model D
python scripts/select_dpo_checkpoint.py --dpo-dir adapters/dpo --merged adapters/student_merged

# 6. Student and student + DPO on the test articles
python -m ch4.cli summarize --split test --model S        # generate_llama.py --adapter adapters/student
python -m ch4.cli summarize --split test --model D        # --base adapters/student_merged --adapter adapters/dpo/best

# 7. Swap test, for each of T, S, D (Appendix 4.A.3)
python -m ch4.cli trace --model T
python -m ch4.cli $TOK swap --model T --articles test.json --pipeline pipeline.jsonl
#    answer runs/requests/swap_T.jsonl with the same model
python -m ch4.cli checks --model T
python scripts/run_claude.py runs/requests/check_T.jsonl runs/responses/check_T.jsonl --max-tokens 4096

# 8. Quality preservation (Claude Opus 5.5 judge, both orders)
python -m ch4.cli judge --comp TQ        # teacher from records vs teacher from plain lines
python -m ch4.cli judge --comp DQ        # student + DPO vs student, both from records
python scripts/run_claude.py runs/requests/judge_TQ.jsonl runs/responses/judge_TQ.jsonl
python scripts/run_claude.py runs/requests/judge_DQ.jsonl runs/responses/judge_DQ.jsonl

# 9. Checker sheets, then Tables A to F (written to runs/tables.md)
python -m ch4.cli sheets evidence --articles test.json --pipeline pipeline.jsonl --gold-ids gold_ids.txt
python -m ch4.cli sheets grounding       # 40 articles x 3 models, one shuffled set, blind to model
python -m ch4.cli sheets relabel         # D10: 20 of them again under new codes, a week later
python -m ch4.cli tables
```

Table E reads `runs/training/sft_log.json`, `runs/training/dpo_log.json`, `adapters/student/selection.json` and
`adapters/dpo/selection.json`; anything else can go in `runs/training/training_log.json` under the keys
`student` and `dpo`.

## Checker sheets

- `runs/labels/evidence_sheet.csv`: one row per trigger or filler of the 30 gold articles; fill `correct`
  (yes/no) and `reason`. Articles and records are in `evidence_packets/`.
- `runs/labels/grounding_sheet.csv`: one row per sentence of the 120 summaries; fill `event_stating`,
  `supported` (yes/no) and `reason`. Each item (G001 ...) has a packet in `grounding_packets/`.
  `KEY_grounding_do_not_open.csv` says which model wrote each summary; leave it closed until labeling is done.
- `runs/labels/relabel_sheet.csv`: 20 of the same summaries under new codes (R01 ...).

## Design decisions in the code

| Chapter 4 | Where |
|---|---|
| Records: selected ACTUAL events, at most five; events with no AMR node left out after the cap and counted (D2) | `records.build_records` |
| Both quality arms get exactly the events that fit in the record block under the 256-token cap | `records.fit_under_cap` |
| Code checks per trigger offset and per filler (a filler fails if an aligned word is not in its sentence) | `records.code_checks` |
| Tags stripped before the judge and the yes-or-no check | `citations.strip_tags` |
| Code tracer: tagged sentence passes on the trigger lemma or two filler head words | `tracer.sentence_passes` |
| Swap, Appendix 4.A.3: fixed 500-article sample; excluded if no candidate event, then if no cited record; random cited record; random candidate, from a sentence with no selected event where one exists (D7) | `pipeline.step_swap` |
| Sign test on the discordant pairs; Wilson intervals | `stats` |
| Judge: both orders, a preference counts only if both agree; teacher record vs plain line, student + DPO vs student (D5) | `pipeline.step_judge_score`, `COMPARISONS` |
| Grounding interval: percentile bootstrap over the 40 articles, same draw for all models, 10,000 resamples, seed 1; paired difference student + DPO minus student | `stats.cluster_bootstrap` |
| Table D sensitivity: ties as half; exact test against 50% | `stats` |
| DPO: β = 0.1, 2 epochs, batch 4; reference policy is the student; checkpoint with the highest validation tracer rate | `scripts/train_dpo.py`, `scripts/select_dpo_checkpoint.py` |

Choices the chapter leaves open, made here:

- **Tracer rate denominator** (open item 4 of the draft notes): the code reports both, tracer-passed sentences
  over all sentences (used for the DPO preference and the "tracer rate on all" column) and over tagged sentences.
- **Event given to the yes-or-no check**: the trigger with its labeled fillers and the article sentence it comes
  from (`pipeline.event_description`). Use the Chapter 3 gold-event wording instead if it differs.
- **Swapped block and the cap**: the block is not re-cut after a swap (4.A.3 leaves the other records unchanged);
  the swap specs record how often it went over 256 tokens.
- **Sentence splitting** of summaries is rule-based, with tags kept on their sentence.
- **DPO learning rate** (1e-5) and **student sampling** temperature for the pairs (1.0) are not in the chapter.
- **Claude calls** use the Batches API at effort `medium`; match the Chapter 3 setting. Refusals count as missing.
- One seed, 20261125, for every random choice except the bootstrap (seed 1, as in the run sheet).

## Tests

```bash
python3 tests/test_units.py                 # parser, tracer, records, swap rules, bootstrap, statistics
python3 tests/test_run_sheet_numbers.py     # reproduces the intervals, p-values and band verdicts of Tables A to D
bash tests/run_e2e.sh <cnn_dailymail.json>  # whole run order on stand-in pipeline output and stand-in models
```

The end-to-end test takes a CNN/DailyMail file in Hugging Face form (a JSON list of `{id, article, highlights}`).
No article text is kept in this repository; put a sample in `tests/data/` (ignored by git) to run it.
`tests/make_fixture.py`, `tests/mock_models.py` and `tests/fake_labels.py` produce stand-in data only; none of
their output is research data. The training and vLLM scripts need a GPU and are not covered by the tests.
