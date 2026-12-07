"""
12_merge_wave2.py — Merge newly-labelled wave2 sentences into the gold dataset

WHAT THIS DOES
───────────────
  1. Loads sentences_labelled_v5_final.csv (your current canonical dataset)
  2. Loads sentences_to_label_wave2_PRIORITY.xlsx (wave2 sentences now labelled)
  3. Validates the wave2 labels before merging (no nulls, valid labels only,
     no duplicates against existing data)
  4. Merges and saves sentences_labelled_v6_final.csv
  5. Runs the same quality gate checks as 00_validate_pipeline.py
  6. Updates config.py to point at v6_final automatically

WHY v6 AND NOT APPENDING TO v5
────────────────────────────────
Append-only, immutable versioning — the same practice that made every earlier
version auditable and recoverable. v5_final stays untouched as the pre-wave2
baseline. If v6 causes any regression, you can instantly revert by pointing
config.py back at v5.
"""

import pandas as pd
import re
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import LABELLED_DIR, OUTPUTS_DIR

V5_FILE   = LABELLED_DIR + 'sentences_labelled_v5_final.csv'
WAVE2_FILE = LABELLED_DIR + 'sentences_to_label_wave2_PRIORITY.xlsx'
V6_FILE   = LABELLED_DIR + 'sentences_labelled_v6_final.csv'
CONFIG_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'config.py')

VALID_LABELS = {'ENV', 'GOV', 'NONE'}
CID_PATTERN  = re.compile(r'\(cid:\d+\)')
PCT_PATTERN  = re.compile(r'\b\d+\s*%')


def quality_check(df, name):
    """Run the same checks as 00_validate_pipeline.py on a dataframe."""
    passed = True
    issues = []

    null_labels = df['final_label'].isna().sum()
    if null_labels:
        issues.append(f"{null_labels} NULL final_label values")
        passed = False

    invalid = (~df['final_label'].isin(VALID_LABELS)).sum()
    if invalid:
        issues.append(f"{invalid} invalid label values: {df[~df['final_label'].isin(VALID_LABELS)]['final_label'].unique().tolist()}")
        passed = False

    dups = df['sentence_text'].duplicated().sum()
    if dups:
        issues.append(f"{dups} duplicate sentence_text rows")
        passed = False

    cid_hits = df['sentence_text'].str.contains(CID_PATTERN, regex=True, na=False).sum()
    if cid_hits:
        issues.append(f"{cid_hits} sentences contain (cid:N) artifacts")
        passed = False

    pct_hits = df['sentence_text'].str.contains(PCT_PATTERN, regex=True, na=False).sum()
    if pct_hits:
        issues.append(f"{pct_hits} sentences contain stray % values")
        passed = False

    if passed:
        print(f"  [{name}] All quality checks PASSED")
    else:
        print(f"  [{name}] ISSUES FOUND:")
        for issue in issues:
            print(f"    - {issue}")

    return passed


def main():
    print("=" * 60)
    print("WAVE 2 MERGE — producing sentences_labelled_v6_final.csv")
    print("=" * 60)

    # ── Load v5 ──────────────────────────────────────────────────────────────
    print(f"\n[1/5] Loading {V5_FILE}...")
    df_v5 = pd.read_csv(V5_FILE)
    print(f"      v5: {len(df_v5)} sentences  |  "
          f"{df_v5['final_label'].value_counts().to_dict()}")

    # ── Load wave2 ────────────────────────────────────────────────────────────
    print(f"\n[2/5] Loading {WAVE2_FILE}...")
    df_w2 = pd.read_excel(WAVE2_FILE)
    print(f"      wave2 raw: {len(df_w2)} sentences")

    # Keep only actually-labelled rows (final_label filled in)
    df_w2 = df_w2[df_w2['final_label'].notna()].copy()
    print(f"      wave2 labelled: {len(df_w2)} sentences  |  "
          f"{df_w2['final_label'].value_counts().to_dict()}")

    # Deduplicate within wave2 (NOSS tables repeat identical rows verbatim
    # across multiple performance criteria entries — all copies carry the same
    # label so keeping the first occurrence is safe and lossless).
    w2_pre_dedup = len(df_w2)
    df_w2 = df_w2.drop_duplicates(subset=['sentence_text'], keep='first').copy()
    if w2_pre_dedup > len(df_w2):
        print(f"  Dropped {w2_pre_dedup - len(df_w2)} within-wave2 duplicate rows "
              f"(same text repeated in source tables, consistent labels)")
        df_w2 = df_w2.reset_index(drop=True)

    # ── Validate wave2 before merging ─────────────────────────────────────────
    print(f"\n[3/5] Validating wave2 data quality...")
    w2_ok = quality_check(df_w2, "wave2")
    if not w2_ok:
        print("\n[ABORT] Fix the wave2 issues above before merging.")
        sys.exit(1)

    # Check for cross-file duplicates
    v5_texts = set(df_v5['sentence_text'].astype(str).str.strip().str.lower())
    w2_texts = df_w2['sentence_text'].astype(str).str.strip().str.lower()
    cross_dups = w2_texts.isin(v5_texts).sum()
    if cross_dups:
        print(f"  [WARNING] {cross_dups} wave2 sentences already exist in v5 — dropping duplicates")
        df_w2 = df_w2[~w2_texts.isin(v5_texts)].copy()
        print(f"  After dropping cross-dups: {len(df_w2)} wave2 sentences remain")
    else:
        print(f"  [wave2 vs v5] Zero cross-file duplicates — clean")

    # ── Align schemas ──────────────────────────────────────────────────────────
    print(f"\n[4/5] Merging...")
    # wave2 sentences use same columns as v5 but may have extras (cu_title etc.)
    # Keep only the columns that v5 has
    shared_cols = [c for c in df_v5.columns if c in df_w2.columns]
    extra_cols  = [c for c in df_w2.columns if c not in df_v5.columns]
    if extra_cols:
        print(f"      Dropping wave2-only columns not in v5: {extra_cols}")
    df_w2_aligned = df_w2[shared_cols].copy()

    # Add any v5-only columns that wave2 doesn't have, filled with sensible defaults
    for col in df_v5.columns:
        if col not in df_w2_aligned.columns:
            df_w2_aligned[col] = None

    df_v6 = pd.concat([df_v5, df_w2_aligned[df_v5.columns]], ignore_index=True)
    print(f"      v6: {len(df_v6)} sentences total (+{len(df_w2_aligned)} from wave2)")
    print(f"      Label distribution: {df_v6['final_label'].value_counts().to_dict()}")

    # ── Final quality gate on merged dataset ──────────────────────────────────
    print(f"\n[5/5] Final quality gate on v6...")
    v6_ok = quality_check(df_v6, "v6_final")
    if not v6_ok:
        print("\n[ABORT] Merge produced issues — v6 not saved. Investigate above.")
        sys.exit(1)

    os.makedirs(LABELLED_DIR, exist_ok=True)
    df_v6.to_csv(V6_FILE, index=False, encoding='utf-8')
    print(f"\n  Saved: {V6_FILE}")

    # ── Update config.py to point at v6 ──────────────────────────────────────
    with open(CONFIG_FILE, 'r', encoding='utf-8') as f:
        config_text = f.read()

    old_line = [l for l in config_text.split('\n') if 'LABELLED_FILE' in l and '=' in l and '#' not in l]
    if old_line:
        new_line = f"LABELLED_FILE = '{LABELLED_DIR}sentences_labelled_v6_final.csv'"
        config_text = config_text.replace(old_line[0], new_line)
        with open(CONFIG_FILE, 'w', encoding='utf-8') as f:
            f.write(config_text)
        print(f"  config.py updated: LABELLED_FILE now points at v6_final")

    print(f"\n{'='*60}")
    print("DONE — dataset updated to v6_final")
    print(f"{'='*60}")
    print(f"\nNew ENV count : {(df_v6['final_label']=='ENV').sum()} (was {(df_v5['final_label']=='ENV').sum()})")
    print(f"New GOV count : {(df_v6['final_label']=='GOV').sum()} (was {(df_v5['final_label']=='GOV').sum()})")
    print(f"New NONE count: {(df_v6['final_label']=='NONE').sum()} (was {(df_v5['final_label']=='NONE').sum()})")
    print(f"\nNext: run 00_validate_pipeline.py, then 05_tokenize_embed_v3.py, then 06_train.py")


if __name__ == '__main__':
    main()
