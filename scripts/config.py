"""
config.py — Single source of truth for all pipeline paths

WHY THIS EXISTS
───────────────
Every script in this pipeline independently hardcoded its own INPUT_FILE /
OUTPUT_FILE constants. That's how "which dataset version is actually live"
became ambiguous — five different scripts each had their own opinion, and
nothing forced them to agree. This file is the ONE place that decision lives.

USAGE
─────
At the top of every script, replace the hardcoded path block with:

    import sys, os
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from config import LABELLED_FILE, SPLITS_DIR, MODELS_DIR, OUTPUTS_DIR

If you ever move to a new dataset version, you change it in exactly ONE place
— here — and every script picks it up automatically.
"""

import os

# ── THE canonical dataset (change this single line when you have a new version) ──
LABELLED_FILE = 'fyp_green_classifier/data/labelled/sentences_labelled_v5_final.csv'

# ── Standard directories ───────────────────────────────────────────────────────
RAW_NOSS_DIR     = 'fyp_green_classifier/data/raw/noss/'
RAW_NOSS_NEW_DIR = 'fyp_green_classifier/data/raw/noss_new/'
RAW_EMASCO_DIR   = 'fyp_green_classifier/data/raw/emasco/'
EXTRACTED_DIR    = 'fyp_green_classifier/data/extracted/'
LABELLED_DIR     = 'fyp_green_classifier/data/labelled/'
SPLITS_DIR       = 'fyp_green_classifier/data/splits/'
EMBEDDINGS_DIR   = 'fyp_green_classifier/data/embeddings/'
GLOVE_FILE       = EMBEDDINGS_DIR + 'glove.6B.300d.txt'
MODELS_DIR       = 'fyp_green_classifier/models/'
OUTPUTS_DIR      = 'fyp_green_classifier/outputs/'
ARCHIVE_DIR      = 'fyp_green_classifier/archive/'

# ── Shared hyperparameters that multiple scripts need to agree on ────────────
RANDOM_SEED         = 42
MAX_VOCAB_SIZE       = 10000
MAX_SEQUENCE_LENGTH  = 100
EMBEDDING_DIM        = 300
TEST_SIZE            = 0.15
VAL_SIZE             = 0.15
GROUP_COL            = 'cu_code'   # the leakage-prevention grouping key

SECTIONS    = ['descriptor', 'work_activities', 'performance_criteria',
               'description', 'tasks']

for _d in (EXTRACTED_DIR, LABELLED_DIR, SPLITS_DIR, MODELS_DIR, OUTPUTS_DIR, ARCHIVE_DIR):
    os.makedirs(_d, exist_ok=True)

if __name__ == '__main__':
    print("Canonical labelled file:", LABELLED_FILE)
    print("Exists:", os.path.exists(LABELLED_FILE))
