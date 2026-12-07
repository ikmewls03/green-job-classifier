"""
10_finalize_dataset.py — Last cleaning pass: prune scrambled augmentation,
                          resolve the flagged-truncated backlog

WHAT THIS DOES AND WHY
───────────────────────
Two known, bounded defects remain in sentences_labelled_v4_clean.csv:

  1. AUGMENTATION SCRAMBLING: ~768 EDA-augmented rows include some where
     Random Swap reordered words inside a fixed multi-word term sitting next
     to its own acronym (e.g. "begp operating standard procedure (sop)"
     instead of "standard operating procedure (sop)"). Confirmed by direct
     inspection. This step detects and DROPS those rows — repair is riskier
     than removal, and per the CU-diversity audit, augmented rows contribute
     no new CU-level diversity anyway, so dropping costs noise, not signal.

  2. FLAGGED-TRUNCATED BACKLOG: 117 rows flagged by 09_clean_contamination.py
     as looking cut-off mid-clause after contamination stripping, plus one
     severely corrupted eMASCO row (S000503) identified separately. There is
     no practical way to recover the missing source text without re-opening
     the original PDFs and manually cross-referencing — out of scope for the
     two-week timeline. DECISION: drop these rows rather than train on
     incomplete sentences. This is a small fraction of the dataset (~3.2%)
     and the alternative (training on broken fragments) is worse.

OUTPUT: sentences_labelled_v5_final.csv — the dataset that 05_tokenize_embed_v3.py
should point at going forward. A full audit trail of every dropped row (with
the reason) is written alongside it for your report's data-cleaning appendix.
"""

import pandas as pd
import re
import os

INPUT_FILE       = 'fyp_green_classifier/archive/sentences_labelled_v4_clean.csv'
OUTPUT_FILE      = 'fyp_green_classifier/data/labelled/sentences_labelled_v5_final.csv'
DROPPED_LOG      = 'fyp_green_classifier/outputs/v5_dropped_rows_audit.csv'
REPORT_FILE      = 'fyp_green_classifier/outputs/v5_finalize_report.txt'

# Known severely-corrupted row identified by manual audit (glued multi-clause eMASCO row)
KNOWN_CORRUPTED_IDS = {'S000503'}

TRUNCATION_ENDERS = {
    'the', 'a', 'an', 'of', 'to', 'and', 'or', 'for', 'with', 'on', 'in', 'as',
    'that', 'which', 'is', 'are', 'all', 'while', 'from', 'at', 'by', 'this',
}


def looks_truncated(text) -> bool:
    t = str(text).strip()
    if not t:
        return True
    words = t.split()
    if len(words) <= 2:
        return True
    last_word = re.sub(r'[^a-zA-Z]', '', words[-1]).lower()
    return last_word in TRUNCATION_ENDERS


def build_canonical_windows(df_originals, width=4):
    """Collect, per acronym, every word-order window seen in ORIGINAL (non-augmented)
    sentences — these are the 'ground truth' phrasings to check augmented text against."""
    canonical = {}
    pattern = re.compile(r'\(([a-z]{2,6})\)')
    for text in df_originals['sentence_text'].dropna():
        for m in pattern.finditer(text):
            acr = m.group(1)
            wm = re.search(r'((?:\S+\s+){1,%d})\(%s\)' % (width, re.escape(acr)), text)
            if wm:
                canonical.setdefault(acr, set()).add(tuple(wm.group(1).split()))
    return canonical


def is_scrambled_acronym_phrase(text, canonical, width=4) -> bool:
    """True if this text contains an acronym whose preceding phrase has the same
    words as some canonical phrasing but in a DIFFERENT order — i.e. Random Swap
    almost certainly reordered a fixed term."""
    pattern = re.compile(r'\(([a-z]{2,6})\)')
    for m in pattern.finditer(str(text)):
        acr = m.group(1)
        if acr not in canonical:
            continue
        wm = re.search(r'((?:\S+\s+){1,%d})\(%s\)' % (width, re.escape(acr)), text)
        if not wm:
            continue
        window = tuple(wm.group(1).split())
        window_set = set(window)
        matches_any_order = window in canonical[acr]
        same_bag_as_some = any(set(c) == window_set for c in canonical[acr])
        if same_bag_as_some and not matches_any_order:
            return True
    return False


def main():
    print("=" * 60)
    print("DATASET FINALIZATION — prune scrambles, resolve backlog")
    print("=" * 60)

    df = pd.read_csv(INPUT_FILE)
    print(f"\nStarting rows: {len(df)}")
    is_aug = df['sentence_id'].astype(str).str.contains('AUG')

    drop_reasons = []   # (sentence_id, reason)

    # ── 1. Known severely-corrupted rows ────────────────────────────────────
    known_mask = df['sentence_id'].isin(KNOWN_CORRUPTED_IDS)
    for sid in df.loc[known_mask, 'sentence_id']:
        drop_reasons.append((sid, 'known_corrupted_glued_eMASCO_row'))
    print(f"\n[1/4] Known corrupted rows (e.g. S000503): {known_mask.sum()}")

    # ── 2. Flagged-truncated backlog ────────────────────────────────────────
    if 'flag_review' in df.columns:
        trunc_mask = df['flag_review'].fillna(False) & ~known_mask
    else:
        trunc_mask = df['sentence_text'].apply(looks_truncated) & ~known_mask
    for sid in df.loc[trunc_mask, 'sentence_id']:
        drop_reasons.append((sid, 'truncated_after_contamination_strip'))
    print(f"[2/4] Truncated-after-cleaning rows: {trunc_mask.sum()}")

    # ── 3. Scrambled augmentation (acronym-anchored fixed phrases) ─────────
    canonical = build_canonical_windows(df[~is_aug])
    scrambled_mask = pd.Series(False, index=df.index)
    aug_idx = df[is_aug].index
    for idx in aug_idx:
        if is_scrambled_acronym_phrase(df.loc[idx, 'sentence_text'], canonical):
            scrambled_mask.loc[idx] = True
    scrambled_mask = scrambled_mask & ~known_mask & ~trunc_mask
    for sid in df.loc[scrambled_mask, 'sentence_id']:
        drop_reasons.append((sid, 'scrambled_acronym_phrase_random_swap'))
    print(f"[3/4] Scrambled-acronym-phrase augmented rows: {scrambled_mask.sum()}")

    drop_mask = known_mask | trunc_mask | scrambled_mask

    # ── 4. Exact duplicates created retroactively by the earlier contamination
    #      strip (an augmented row and its parent both lost their only distinguishing
    #      junk token, collapsing them to identical text). Keep the ORIGINAL,
    #      drop the augmented duplicate — found by the validation gate, not by
    #      the original cleaning pass.
    df_pre_dedup = df[~drop_mask].copy()
    dup_text_mask = df_pre_dedup['sentence_text'].duplicated(keep=False)
    dup_groups = df_pre_dedup[dup_text_mask].groupby('sentence_text')
    exact_dup_drop_ids = set()
    for _, grp in dup_groups:
        is_aug_in_grp = grp['sentence_id'].astype(str).str.contains('AUG')
        if is_aug_in_grp.any() and (~is_aug_in_grp).any():
            # Keep the original(s), drop the augmented copy/copies
            exact_dup_drop_ids.update(grp.loc[is_aug_in_grp, 'sentence_id'])
        else:
            # No original present in this group (rare) — keep first, drop rest
            exact_dup_drop_ids.update(grp['sentence_id'].iloc[1:])
    exact_dup_mask = df['sentence_id'].isin(exact_dup_drop_ids) & ~drop_mask
    for sid in df.loc[exact_dup_mask, 'sentence_id']:
        drop_reasons.append((sid, 'exact_duplicate_after_contamination_strip'))
    print(f"[4/4] Exact duplicates created by earlier contamination-strip: {exact_dup_mask.sum()}")

    drop_mask = drop_mask | exact_dup_mask
    df_dropped = df[drop_mask].copy()
    df_dropped['drop_reason'] = [dict(drop_reasons).get(sid, 'unknown') for sid in df_dropped['sentence_id']]
    df_final = df[~drop_mask].copy()

    print(f"\nTotal dropped : {drop_mask.sum()} ({drop_mask.sum()/len(df)*100:.1f}%)")
    print(f"Final dataset : {len(df_final)} rows")
    print(f"\nFinal label distribution:")
    print(df_final['final_label'].value_counts().to_string())

    os.makedirs(os.path.dirname(OUTPUT_FILE), exist_ok=True)
    os.makedirs(os.path.dirname(REPORT_FILE), exist_ok=True)

    df_final.to_csv(OUTPUT_FILE, index=False, encoding='utf-8')
    df_dropped.to_csv(DROPPED_LOG, index=False, encoding='utf-8')

    with open(REPORT_FILE, 'w', encoding='utf-8') as f:
        f.write("DATASET FINALIZATION REPORT\n")
        f.write("=" * 60 + "\n\n")
        f.write(f"Input  : {INPUT_FILE} ({len(df)} rows)\n")
        f.write(f"Output : {OUTPUT_FILE} ({len(df_final)} rows)\n\n")
        f.write(f"Dropped — known corrupted        : {known_mask.sum()}\n")
        f.write(f"Dropped — truncated after cleaning: {trunc_mask.sum()}\n")
        f.write(f"Dropped — scrambled augmentation  : {scrambled_mask.sum()}\n")
        f.write(f"Total dropped                     : {drop_mask.sum()} "
                f"({drop_mask.sum()/len(df)*100:.1f}%)\n\n")
        f.write("Final label distribution:\n")
        f.write(df_final['final_label'].value_counts().to_string())

    print(f"\nSaved:\n  {OUTPUT_FILE}\n  {DROPPED_LOG}\n  {REPORT_FILE}")
    print("\nNext: point 05_tokenize_embed_v3.py's INPUT_FILE at sentences_labelled_v5_final.csv")


if __name__ == '__main__':
    main()
