"""
05_merge_labelled_new.py — Merge new labelled batch into existing dataset

This is the CRITICAL safety step. It:
  1. Loads your existing gold labels (sentences_labelled_v2.csv)
  2. Loads the new manually-labelled batch (sentences_to_label_new.xlsx)
  3. Validates the new labels (only ENV/GOV/NONE allowed)
  4. Deduplicates — no sentence from new batch can already be in existing
  5. Merges and saves as sentences_labelled_v3.csv

Run AFTER you have finished manually labelling sentences_to_label_new.xlsx.
DO NOT run before labelling is complete.
"""

import pandas as pd
import os

# ── Paths ─────────────────────────────────────────────────────────────────────
EXISTING_LABELLED = 'fyp_green_classifier/data/labelled/sentences_labelled_v2.csv'
NEW_LABELLED_XLSX = 'fyp_green_classifier/data/labelled/sentences_to_label_new.xlsx'
OUTPUT_CSV        = 'fyp_green_classifier/data/labelled/sentences_labelled_v3.csv'

VALID_LABELS = {'ENV', 'GOV', 'NONE'}


def run_merge():
    print("=" * 60)
    print("STEP 5 — MERGE: New labels into existing dataset")
    print("=" * 60)
    print("\n⚠️  This merges into a NEW file (sentences_labelled_v3.csv).")
    print("   Your existing sentences_labelled_v2.csv is NOT modified.\n")

    # ── Load existing gold labels ─────────────────────────────────────────────
    if not os.path.exists(EXISTING_LABELLED):
        print(f"[ERROR] Existing labelled file not found: {EXISTING_LABELLED}")
        return

    df_existing = pd.read_csv(EXISTING_LABELLED)
    print(f"  Existing labelled sentences : {len(df_existing)}")
    print(f"  Label distribution (current):")
    for label, count in df_existing['final_label'].value_counts().items():
        pct = count / len(df_existing) * 100
        print(f"    {label:<5}: {count:>4} ({pct:.1f}%)")

    existing_sentences = set(df_existing['sentence_text'].str.lower().str.strip())

    # ── Load new manually-labelled batch ──────────────────────────────────────
    if not os.path.exists(NEW_LABELLED_XLSX):
        print(f"\n[ERROR] New labelled file not found: {NEW_LABELLED_XLSX}")
        print("Run 04_keyword_prelabel_new.py first, then label the Excel file.")
        return

    df_new = pd.read_excel(NEW_LABELLED_XLSX, sheet_name='Sentences to Label')
    print(f"\n  New batch loaded            : {len(df_new)} sentences")

    # ── Validation ────────────────────────────────────────────────────────────
    print("\n  Running validation checks...")

    # 1. Check for missing final_label
    missing = df_new['final_label'].isna().sum()
    if missing > 0:
        print(f"  [WARNING] {missing} rows have empty final_label — defaulting to NONE")
        df_new['final_label'] = df_new['final_label'].fillna('NONE')

    # 2. Check for invalid labels
    invalid_mask  = ~df_new['final_label'].isin(VALID_LABELS)
    invalid_count = invalid_mask.sum()
    if invalid_count > 0:
        print(f"  [WARNING] {invalid_count} rows have invalid labels:")
        print(df_new.loc[invalid_mask, ['sentence_id','final_label','sentence_text']].to_string())
        print(f"  → These will be set to NONE. Fix them in the Excel before re-running.")
        df_new.loc[invalid_mask, 'final_label'] = 'NONE'

    # 3. Check reviewed column
    not_reviewed = (df_new['reviewed'] == False).sum()
    if not_reviewed > 0:
        print(f"  [INFO] {not_reviewed} sentences marked as not reviewed.")
        print(f"         Proceeding anyway — set 'reviewed'=True when you're confident.")

    print(f"  ✓ Validation complete")

    # ── Deduplicate new batch against existing ────────────────────────────────
    before = len(df_new)
    df_new = df_new[
        ~df_new['sentence_text'].str.lower().str.strip().isin(existing_sentences)
    ]
    dupes = before - len(df_new)
    if dupes > 0:
        print(f"\n  Duplicate sentences removed : {dupes} (already in existing dataset)")

    # Also deduplicate within new batch
    before_internal = len(df_new)
    df_new = df_new.drop_duplicates(subset=['sentence_text'])
    internal_dupes = before_internal - len(df_new)
    if internal_dupes > 0:
        print(f"  Internal duplicates removed : {internal_dupes}")

    print(f"  New unique sentences to add : {len(df_new)}")

    if len(df_new) == 0:
        print("\n[WARNING] No new sentences to add after deduplication.")
        return

    # ── Align columns with existing dataset ──────────────────────────────────
    required_cols = list(df_existing.columns)
    for col in required_cols:
        if col not in df_new.columns:
            df_new[col] = '' if col != 'reviewed' else True

    # Assign new sentence IDs continuing from existing
    last_id = len(df_existing)
    df_new = df_new.reset_index(drop=True)
    df_new['sentence_id'] = [f"S{last_id + i + 1}" for i in range(len(df_new))]

    # Keep only columns that exist in the existing dataset
    df_new = df_new[[c for c in required_cols if c in df_new.columns]]

    # ── Merge ─────────────────────────────────────────────────────────────────
    df_merged = pd.concat([df_existing, df_new], ignore_index=True)
    df_merged.to_csv(OUTPUT_CSV, index=False, encoding='utf-8')

    # ── Final report ──────────────────────────────────────────────────────────
    new_dist = df_new['final_label'].value_counts()

    print("\n" + "=" * 60)
    print("STEP 5 MERGE COMPLETE")
    print("=" * 60)

    print(f"\n  {'Label':<8} {'Before':>8} {'Added':>8} {'After':>8}")
    print(f"  {'-'*36}")
    for label in ['ENV', 'GOV', 'NONE']:
        before_c = df_existing['final_label'].value_counts().get(label, 0)
        added_c  = new_dist.get(label, 0)
        after_c  = df_merged['final_label'].value_counts().get(label, 0)
        print(f"  {label:<8} {before_c:>8} {added_c:>+8} {after_c:>8}")
    print(f"  {'-'*36}")
    b_total = len(df_existing)
    a_total = len(df_merged)
    print(f"  {'TOTAL':<8} {b_total:>8} {len(df_new):>+8} {a_total:>8}")

    print(f"\n  ✅ Existing file UNTOUCHED : {EXISTING_LABELLED}")
    print(f"  ✅ New merged file saved   : {OUTPUT_CSV}")
    print(f"\n  ── NEXT STEPS ────────────────────────────────────────────")
    print(f"  1. Open {OUTPUT_CSV} — spot-check the appended rows")
    print(f"  2. Update INPUT_FILE in 05_tokenize_embed_v2.py:")
    print(f"       INPUT_FILE = 'fyp_green_classifier/data/labelled/sentences_labelled_v3.csv'")
    print(f"  3. Run the training pipeline:")
    print(f"       python fyp_green_classifier\\scripts\\05_tokenize_embed_v2.py")
    print(f"       python fyp_green_classifier\\scripts\\06_train_v4.py")
    print(f"       python fyp_green_classifier\\scripts\\07_evaluate_v2.py")


if __name__ == '__main__':
    run_merge()
