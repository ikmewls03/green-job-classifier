"""
00_reorganize_archive.py — Move superseded files out of the live folder

WHY: version sprawl (v2/v3/v3_aug/v3_aug2/v4/v4_clean all sitting in the same
live folder) was identified as an architectural risk — it's how "which file is
real" confusion happens. This script doesn't delete anything (nothing is ever
deleted), it just moves superseded versions into archive/ so the live folder
only contains what's actually current.

SAFE TO RUN MULTIPLE TIMES — uses shutil.move, skips files that don't exist
or are already archived.

Run this BEFORE doing any further pipeline work, from your project root.
"""

import os
import shutil

LABELLED_DIR = 'fyp_green_classifier/data/labelled/'
SCRIPTS_DIR  = 'fyp_green_classifier/scripts/'
ARCHIVE_DIR  = 'fyp_green_classifier/archive/'

# Dataset versions superseded by sentences_labelled_v5_final.csv
SUPERSEDED_DATA = [
    'sentences_labelled_v2.csv', 'sentences_labelled_v2.xlsx',
    'sentences_labelled_v3.csv',
    'sentences_labelled_v3_aug.csv',
    'sentences_labelled_v3_aug2.csv',
    'sentences_labelled_v4.csv',            # uncleaned — superseded by v4_clean
    'sentences_labelled_v4_clean.csv',      # superseded by v5_final (scrambles/backlog pruned)
]

# Scripts superseded by their corrected/successor versions
SUPERSEDED_SCRIPTS = [
    '05_tokenize_embed_v2.py',   # superseded by v3 (group-aware split)
    '09_clean_contamination.py',  # superseded by 10_finalize_dataset.py (does more)
]


def archive(files, src_dir, label):
    os.makedirs(ARCHIVE_DIR, exist_ok=True)
    moved, skipped = 0, 0
    for fname in files:
        src = os.path.join(src_dir, fname)
        dst = os.path.join(ARCHIVE_DIR, fname)
        if os.path.exists(src):
            shutil.move(src, dst)
            print(f"  [{label}] archived: {fname}")
            moved += 1
        else:
            skipped += 1
    print(f"  {label}: {moved} archived, {skipped} not found (already moved or never existed)\n")


if __name__ == '__main__':
    print("=" * 60)
    print("ARCHIVING SUPERSEDED FILES")
    print("=" * 60)
    archive(SUPERSEDED_DATA, LABELLED_DIR, "data")
    archive(SUPERSEDED_SCRIPTS, SCRIPTS_DIR, "scripts")
    print("Live folder now contains only the current dataset/scripts.")
    print(f"Everything else is preserved (not deleted) under: {ARCHIVE_DIR}")
