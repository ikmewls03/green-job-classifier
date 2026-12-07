"""
11b_rank_candidates.py — Rank candidate CUs by ENV strength, show the cost
                          of labelling top-N, let you pick a realistic cutoff

WHY THIS EXISTS
───────────────
Given 2 days left, labelling all 640 candidate sentences across 34 CUs isn't
realistic alongside everything else still needed (merge, retrain, evaluate,
deploy, write-up). Since the actual goal is more DISTINCT ENV CUs (not
maximum sentence coverage), this ranks candidates by ENV signal strength so
you can deliberately choose a cutoff that fits your real remaining time,
rather than guessing via the threshold knob.

WHAT IT DOES
────────────
  1. Reads your already-generated sentences_to_label_wave2.xlsx
  2. Groups by cu_code, counts ENV-suggested sentences per CU
  3. Sorts CUs by that count, descending (strongest signal first)
  4. Prints a cost table: "if you label the top N CUs, that's X sentences"
  5. Splits the file into TWO outputs based on the N you choose:
       sentences_to_label_wave2_PRIORITY.xlsx  → label this one
       sentences_to_label_wave2_DEFERRED.xlsx  → set aside, optional later

USAGE
─────
  Run once to see the cost table, decide on N, then run again with
  TOP_N_CUS set to your chosen number to produce the split files.
"""

import pandas as pd
import os

INPUT_FILE = 'fyp_green_classifier/data/labelled/sentences_to_label_wave2.xlsx'
PRIORITY_OUT = 'fyp_green_classifier/data/labelled/sentences_to_label_wave2_PRIORITY.xlsx'
DEFERRED_OUT = 'fyp_green_classifier/data/labelled/sentences_to_label_wave2_DEFERRED.xlsx'

# Set this AFTER reviewing the cost table printed on first run.
# Leave as None to just see the table without splitting yet.
TOP_N_CUS = 10


def main():
    df = pd.read_excel(INPUT_FILE)
    print(f"Loaded: {len(df)} sentences across {df['cu_code'].nunique()} candidate CUs\n")

    env_counts = df[df['suggested_label'] == 'ENV'].groupby('cu_code').size()
    cu_sizes = df.groupby('cu_code').size()
    ranking = pd.DataFrame({
        'env_sentence_count': env_counts,
        'total_sentences': cu_sizes
    }).fillna(0).sort_values('env_sentence_count', ascending=False)
    ranking['cumulative_sentences'] = ranking['total_sentences'].cumsum()

    print("=" * 60)
    print("COST TABLE — choose your cutoff based on time available")
    print("=" * 60)
    n_cus = len(ranking)
    for n in [5, 10, 15, 20, 25, n_cus]:
        if n > n_cus:
            continue
        top = ranking.head(n)
        print(f"  Top {n:2d} CUs -> {int(top['total_sentences'].sum()):4d} sentences to label "
              f"(ENV-strength range {int(top['env_sentence_count'].min())}-{int(top['env_sentence_count'].max())})")

    print(f"\nFull ranking saved to: fyp_green_classifier/outputs/wave2_cu_ranking.csv")
    os.makedirs('fyp_green_classifier/outputs', exist_ok=True)
    ranking.to_csv('fyp_green_classifier/outputs/wave2_cu_ranking.csv')

    if TOP_N_CUS is None:
        print("\nSet TOP_N_CUS at the top of this script to your chosen cutoff, then re-run "
              "to generate the PRIORITY/DEFERRED split files.")
        return

    priority_cus = set(ranking.head(TOP_N_CUS).index)
    df_priority = df[df['cu_code'].isin(priority_cus)]
    df_deferred = df[~df['cu_code'].isin(priority_cus)]

    df_priority.to_excel(PRIORITY_OUT, index=False)
    df_deferred.to_excel(DEFERRED_OUT, index=False)

    print(f"\nSplit complete:")
    print(f"  PRIORITY (label this) : {len(df_priority)} sentences, {len(priority_cus)} CUs -> {PRIORITY_OUT}")
    print(f"  DEFERRED (optional)   : {len(df_deferred)} sentences -> {DEFERRED_OUT}")


if __name__ == '__main__':
    main()
