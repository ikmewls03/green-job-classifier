"""
05_merge_extra.py — Merge Claude-labelled extra sentences into v3_aug2 → v4

PURPOSE:
    Takes the Claude-reviewed sentences_to_label_extra.xlsx and merges it
    with the existing gold label base (sentences_labelled_v3_aug2.csv) to
    produce sentences_labelled_v4.csv — the new training source.

    v3_aug2 is NEVER modified. v4 is a NEW file.
    Safe rollback: delete v4 and revert 05_tokenize INPUT_FILE to v3_aug2.

INPUTS:
    fyp_green_classifier/data/labelled/sentences_labelled_v3_aug2.csv  ← DO NOT MODIFY
    fyp_green_classifier/data/labelled/sentences_to_label_extra.xlsx   ← Claude-reviewed

OUTPUT:
    fyp_green_classifier/data/labelled/sentences_labelled_v4.csv

AFTER THIS:
    Change INPUT_FILE in 05_tokenize_embed_v2.py to sentences_labelled_v4.csv
    then re-run the full training pipeline.
"""

import pandas as pd
import os

# ── Paths ─────────────────────────────────────────────────────────────────────
EXISTING_GOLD = 'fyp_green_classifier/data/labelled/sentences_labelled_v3_aug2.csv'
EXTRA_XLSX    = 'fyp_green_classifier/data/labelled/sentences_to_label_extra.xlsx'
OUTPUT_CSV    = 'fyp_green_classifier/data/labelled/sentences_labelled_v4.csv'

VALID_LABELS  = {'ENV', 'GOV', 'NONE'}


def run_merge_extra():
    print("=" * 65)
    print("STAGE 5 (EXTRA) — Merge extra labels into gold → v4")
    print("=" * 65)
    print("\n  v3_aug2 is NOT modified. v4 is a new file.")
    print("  Rollback: delete v4, revert INPUT_FILE in 05_tokenize.\n")

    # ── Validate files exist ──────────────────────────────────────────────────
    for f in [EXISTING_GOLD, EXTRA_XLSX]:
        if not os.path.exists(f):
            print(f"  [ERROR] Not found: {f}")
            return

    # ── Load existing gold labels ─────────────────────────────────────────────
    df_gold = pd.read_csv(EXISTING_GOLD)
    print(f"  Existing gold (v3_aug2)      : {len(df_gold):>5} sentences")
    print(f"  Label distribution (current):")
    for label, count in df_gold['final_label'].value_counts().items():
        pct = count / len(df_gold) * 100
        print(f"    {label:<5}: {count:>4} ({pct:.1f}%)")

    gold_sentences = set(df_gold['sentence_text'].str.lower().str.strip())

    # ── Load Claude-reviewed extra sentences ──────────────────────────────────
    df_extra = pd.read_excel(EXTRA_XLSX, sheet_name='Extra Sentences')
    print(f"\n  Extra sentences loaded       : {len(df_extra):>5}")

    # ── Validation ────────────────────────────────────────────────────────────
    print("\n  Running validation...")

    # 1. Missing final_label
    missing = df_extra['final_label'].isna().sum()
    if missing > 0:
        print(f"  [WARNING] {missing} rows missing final_label → defaulting to NONE")
        print(f"            Review these before re-running.")
        df_extra['final_label'] = df_extra['final_label'].fillna('NONE')

    # 2. Invalid labels
    invalid_mask  = ~df_extra['final_label'].isin(VALID_LABELS)
    invalid_count = invalid_mask.sum()
    if invalid_count > 0:
        print(f"  [WARNING] {invalid_count} invalid labels found:")
        print(df_extra.loc[invalid_mask, ['sentence_id', 'final_label', 'sentence_text']].to_string())
        df_extra.loc[invalid_mask, 'final_label'] = 'NONE'

    # 3. Not reviewed
    if 'reviewed' in df_extra.columns:
        not_reviewed = (df_extra['reviewed'] == False).sum()
        if not_reviewed > 0:
            print(f"  [INFO] {not_reviewed} rows marked reviewed=False — proceeding anyway.")

    print(f"  Validation complete ✓")

    # ── Dedup extra against gold ──────────────────────────────────────────────
    before = len(df_extra)
    df_extra = df_extra[
        ~df_extra['sentence_text'].str.lower().str.strip().isin(gold_sentences)
    ]
    dupes = before - len(df_extra)
    if dupes > 0:
        print(f"\n  Duplicates vs gold removed   : {dupes}")

    # Internal dedup within extra
    before_int = len(df_extra)
    df_extra = df_extra.drop_duplicates(subset=['sentence_text'])
    int_dupes = before_int - len(df_extra)
    if int_dupes > 0:
        print(f"  Internal duplicates removed  : {int_dupes}")

    print(f"  New sentences to add         : {len(df_extra):>5}")

    if len(df_extra) == 0:
        print("\n  [WARNING] No new sentences after dedup — nothing to merge.")
        return

    # ── Align columns with gold ───────────────────────────────────────────────
    required_cols = list(df_gold.columns)
    for col in required_cols:
        if col not in df_extra.columns:
            df_extra[col] = '' if col != 'reviewed' else True

    # Reassign sentence IDs continuing from last gold ID
    last_id = len(df_gold)
    df_extra = df_extra.reset_index(drop=True)
    df_extra['sentence_id'] = [f"S{last_id + i + 1}" for i in range(len(df_extra))]

    # Keep only columns matching gold
    df_extra = df_extra[[c for c in required_cols if c in df_extra.columns]]

    # ── Merge ─────────────────────────────────────────────────────────────────
    df_v4 = pd.concat([df_gold, df_extra], ignore_index=True)
    df_v4.to_csv(OUTPUT_CSV, index=False, encoding='utf-8')

    # ── Final report ──────────────────────────────────────────────────────────
    new_dist  = df_extra['final_label'].value_counts()

    print("\n" + "=" * 65)
    print("STAGE 5 (EXTRA) MERGE COMPLETE")
    print("=" * 65)
    print(f"\n  {'Label':<8} {'v3_aug2':>8} {'Added':>8} {'v4':>8}")
    print(f"  {'-'*38}")
    for label in ['ENV', 'GOV', 'NONE']:
        before_c = df_gold['final_label'].value_counts().get(label, 0)
        added_c  = new_dist.get(label, 0)
        after_c  = df_v4['final_label'].value_counts().get(label, 0)
        print(f"  {label:<8} {before_c:>8} {added_c:>+8} {after_c:>8}")
    print(f"  {'-'*38}")
    print(f"  {'TOTAL':<8} {len(df_gold):>8} {len(df_extra):>+8} {len(df_v4):>8}")

    print(f"\n  ✅ v3_aug2 UNTOUCHED : {EXISTING_GOLD}")
    print(f"  ✅ v4 saved          : {OUTPUT_CSV}")
    print(f"\n  ── NEXT STEPS ──────────────────────────────────────────────")
    print(f"  1. Open 05_tokenize_embed_v2.py")
    print(f"  2. Change INPUT_FILE to:")
    print(f"       'fyp_green_classifier/data/labelled/sentences_labelled_v4.csv'")
    print(f"  3. Run: python fyp_green_classifier\\scripts\\05_tokenize_embed_v2.py")
    print(f"  4. Run: python fyp_green_classifier\\scripts\\06_train.py")
    print(f"  5. Run: python fyp_green_classifier\\scripts\\07_evaluate.py")
    print(f"  6. Compare metrics against backup (88.6% acc, 89.7% ENV recall)")
    print(f"     If worse → revert best_model.keras from best_model_BACKUP_v6_final.keras")


if __name__ == '__main__':
    run_merge_extra()
