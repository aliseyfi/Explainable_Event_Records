"""Fixed settings of Chapter 4. Values marked "Chapter 3" must match the Chapter 3 run."""

MAX_EVENTS = 5            # Chapter 3: at most five selected ACTUAL events per article
BLOCK_CAP_TOKENS = 256    # Chapter 3: event block cap (Section 3.5.1)
ARTICLE_CAP_TOKENS = 1024 # Chapter 3: article prefix
ROLES = ["ARG0", "ARG1", "time", "location"]

SEED = 20261125           # one seed for every random choice in Chapter 4
SWAP_SAMPLE = 500         # D3: swap test articles per model
QUALITY_SAMPLE = 1000     # D3: quality test uses all 1,000 test articles
GROUNDING_ARTICLES = 40   # D4: checker labels 40 articles x 3 models
EVIDENCE_ARTICLES = 30    # E4.1: gold articles read by the checker
RELABEL_ITEMS = 20        # D10: re-label after a week

# Models (Appendix B.6 of Chapter 3)
JUDGE_MODEL = "claude-opus-5-5"
TEACHER_MODEL = "gpt-6.1-sol"
STUDENT_BASE = "meta-llama/Llama-3.1-8B-Instruct"

# LoRA, Chapter 3 Appendix B.6
LORA = dict(r=16, lora_alpha=32, lora_dropout=0.05, target_modules=["q_proj", "v_proj"])
SFT = dict(num_train_epochs=3, learning_rate=2e-4, per_device_train_batch_size=4)
