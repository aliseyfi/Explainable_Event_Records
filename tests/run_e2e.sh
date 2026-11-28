#!/usr/bin/env bash
# TEST ONLY: the whole run sheet on stand-in pipeline output and stand-in models.
# Usage: bash tests/run_e2e.sh <cnn_dailymail.json>
set -euo pipefail
SRC=$1; F=tests/_fixture; R=tests/_runs
rm -rf "$F" "$R"
python3 tests/make_fixture.py "$SRC" "$F"
ch4() { python3 -m ch4.cli --out "$R" "$@"; }
mock() { python3 tests/mock_models.py "$R/requests/$1.jsonl" "$R/responses/$1.jsonl"; }
mkdir -p "$R/responses"
for s in test train val; do ch4 build --articles "$F/articles_$s.json" --pipeline "$F/pipeline.jsonl" --split $s > /dev/null; done
cat "$R/build_stats_test.json"
ch4 summarize --split test --model T --cond rec;   mock sum_T_rec_test
ch4 summarize --split test --model T --cond plain; mock sum_T_plain_test
for s in train val; do ch4 summarize --split $s --model T; mock sum_T_rec_$s; done
ch4 sft-data
for s in train val; do ch4 summarize --split $s --model S --samples 2; mock sum_S_rec_${s}_x2; done
ch4 dpo-pairs
ch4 summarize --split test --model S; mock sum_S_rec_test
ch4 summarize --split test --model D; mock sum_D_rec_test
for m in T S D; do
  ch4 trace --model $m
  ch4 swap --model $m --articles "$F/articles_test.json" --pipeline "$F/pipeline.jsonl"; mock swap_$m
  ch4 checks --model $m; mock check_$m
done
ch4 judge --comp TQ; mock judge_TQ
ch4 judge --comp DQ; mock judge_DQ
ch4 sheets evidence --articles "$F/articles_test.json" --pipeline "$F/pipeline.jsonl" --gold-ids "$F/gold_ids.txt"
ch4 sheets grounding
ch4 sheets relabel
python3 tests/fake_labels.py "$R/labels"
ch4 tables
