"""
13_evaluate_emasco.py — Isolate eMASCO-sourced sentences within the test split
                          and evaluate the model on them specifically

WHY THIS EXISTS
────────────────
Every evaluation so far (07_evaluate.py, 09_cu_verdict_eval.py) reports metrics
across the WHOLE test set — NOSS + eMASCO combined. eMASCO is a real minority
inside that mix (502 of 3,561 sentences, ~14%), so its performance could be
quietly dragging the average down, or riding along fine, without either being
visible. This script isolates eMASCO-only test sentences and reports metrics
for that slice alone.

MECHANISM
─────────
test_meta.csv (saved by 05_tokenize_embed_v3.py) has cu_code + final_label per
test sentence, but not 'source'. Since eMASCO cu_codes use a distinct format
(e.g. "6111-17") with zero overlap against NOSS cu_codes (e.g. "F432-009-5:
2025-C05" — confirmed no collisions), we recover 'source' by joining test_meta
back to the canonical labelled dataset on cu_code.

STRUCTURAL NOTE — read before interpreting results
─────────────────────────────────────────────────────
eMASCO CUs average only 3.26 sentences each (versus NOSS's often 10+), because
each eMASCO entry is a full job profile, not a detailed multi-duty CU. This
means eMASCO CU-level verdict behaves structurally differently — less room to
reach the "≥2 ENV sentences" threshold — independent of model quality. Sentence-
level metrics are the fairer comparison; CU-level is reported for completeness
but interpret cautiously given the low sentence-per-CU ceiling.

USAGE: place in fyp_green_classifier/scripts/, run after 05_tokenize_embed_v3.py
and 06_train.py have produced the current test split + model.
"""

import os
import sys
import pickle
import numpy as np
import pandas as pd
import tensorflow as tf
import tensorflow.keras.backend as K
from tensorflow.keras.models import load_model
from tensorflow.keras.layers import Layer
from sklearn.metrics import (precision_score, recall_score, f1_score,
                              accuracy_score, confusion_matrix, classification_report)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import SPLITS_DIR, MODELS_DIR, OUTPUTS_DIR, LABELLED_FILE

CHECKPOINT                = 'best_gov'
ENV_CONFIDENCE_THRESHOLD  = 0.50   # matches the finalized system-wide threshold
MIN_ENV_SENTENCES         = 2


class AttentionLayer(Layer):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)

    def build(self, input_shape):
        self.W = self.add_weight('att_weight', shape=(input_shape[-1], 1),
                                 initializer='glorot_uniform', trainable=True)
        self.b = self.add_weight('att_bias',   shape=(input_shape[1], 1),
                                 initializer='zeros',          trainable=True)
        super().build(input_shape)

    def call(self, x):
        e = K.tanh(K.dot(x, self.W) + self.b)
        a = K.softmax(e, axis=1)
        return K.sum(x * a, axis=1)

    def compute_output_shape(self, input_shape):
        return (input_shape[0], input_shape[-1])


def main():
    print("=" * 60)
    print("eMASCO-SPECIFIC EVALUATION (within existing test split)")
    print("=" * 60)

    # ── Load splits ────────────────────────────────────────────────────────
    X_test   = np.load(SPLITS_DIR + 'X_test.npy')
    sec_test = np.load(SPLITS_DIR + 'sec_test.npy')
    y_test   = np.load(SPLITS_DIR + 'y_test.npy')

    with open(MODELS_DIR + 'label_encoder.pkl', 'rb') as f:
        le = pickle.load(f)

    model_file = (MODELS_DIR + f'best_model_{CHECKPOINT}.keras'
                  if CHECKPOINT == 'best_gov'
                  else MODELS_DIR + 'best_model.keras')
    model = load_model(model_file, compile=False,
                       custom_objects={'AttentionLayer': AttentionLayer})
    print(f"  Model loaded: {model_file}")

    # ── Load test metadata + recover source via cu_code join ─────────────────
    test_meta_path = SPLITS_DIR + 'test_meta.csv'
    if not os.path.exists(test_meta_path):
        print(f"\n[SETUP NEEDED] {test_meta_path} not found. Re-run 05_tokenize_embed_v3.py first.")
        sys.exit(1)

    test_meta = pd.read_csv(test_meta_path)
    assert len(test_meta) == len(y_test), "test_meta row count mismatch — re-run 05_tokenize_embed_v3.py"

    canonical = pd.read_csv(LABELLED_FILE)
    cu_to_source = canonical.drop_duplicates('cu_code').set_index('cu_code')['source']
    test_meta = test_meta.copy()
    test_meta['source'] = test_meta['cu_code'].map(cu_to_source)

    unmapped = test_meta['source'].isna().sum()
    if unmapped:
        print(f"  [WARNING] {unmapped} test sentences could not be mapped to a source "
              f"(cu_code not found in canonical file) — excluded from this analysis")

    is_emasco = (test_meta['source'] == 'emasco').values
    n_emasco  = is_emasco.sum()
    n_noss    = (test_meta['source'] == 'noss').sum()
    print(f"\n  Test set composition: {n_emasco} eMASCO sentences, {n_noss} NOSS sentences "
          f"(of {len(test_meta)} total)")

    if n_emasco == 0:
        print("\n[STOP] Zero eMASCO sentences landed in this test split — nothing to evaluate.")
        print("This can happen by chance with group-based splitting. Try a different seed,")
        print("or note in your report that eMASCO representation in test was zero this run.")
        sys.exit(0)

    # ── Predict on FULL test set, then slice to eMASCO rows ──────────────────
    probs       = model.predict([X_test, sec_test], verbose=0)
    pred_labels = np.argmax(probs, axis=1)
    env_idx     = list(le.classes_).index('ENV')
    gov_idx     = list(le.classes_).index('GOV')

    y_emasco    = y_test[is_emasco]
    pred_emasco = pred_labels[is_emasco]
    probs_emasco = probs[is_emasco]

    # ── Sentence-level metrics, eMASCO only ───────────────────────────────────
    print(f"\n{'='*60}")
    print(f"SENTENCE-LEVEL METRICS — eMASCO ONLY (n={n_emasco})")
    print(f"{'='*60}")
    acc = accuracy_score(y_emasco, pred_emasco)
    print(f"\n  Accuracy: {acc:.4f} ({acc*100:.1f}%)")
    print(f"\n{classification_report(y_emasco, pred_emasco, target_names=le.classes_, zero_division=0)}")

    # ── Compare against whole-test-set metrics for context ───────────────────
    acc_all = accuracy_score(y_test, pred_labels)
    macro_f1_emasco = f1_score(y_emasco, pred_emasco, average='macro', zero_division=0)
    macro_f1_all    = f1_score(y_test, pred_labels, average='macro', zero_division=0)
    print(f"  {'-'*56}")
    print(f"  eMASCO accuracy  : {acc:.4f}   |  Whole-test accuracy : {acc_all:.4f}")
    print(f"  eMASCO macro F1  : {macro_f1_emasco:.4f}   |  Whole-test macro F1 : {macro_f1_all:.4f}")

    # ── CU-level verdict, eMASCO only (interpret cautiously — see docstring) ─
    print(f"\n{'='*60}")
    print(f"CU-LEVEL VERDICT — eMASCO ONLY (interpret with caution: avg 3.26 sent/CU)")
    print(f"{'='*60}")

    emasco_meta = test_meta[is_emasco].copy()
    emasco_meta['true_is_env'] = (emasco_meta['final_label'] == 'ENV')
    env_confidence_emasco = probs_emasco[:, env_idx]
    emasco_meta['pred_is_env_conf'] = (
        (pred_emasco == env_idx) & (env_confidence_emasco >= ENV_CONFIDENCE_THRESHOLD)
    )

    cu_agg = emasco_meta.groupby('cu_code').agg(
        true_env_count=('true_is_env', 'sum'),
        pred_env_count=('pred_is_env_conf', 'sum'),
        total_sentences=('final_label', 'count'),
    ).reset_index()
    cu_agg['true_verdict'] = cu_agg['true_env_count'] >= MIN_ENV_SENTENCES
    cu_agg['pred_verdict'] = cu_agg['pred_env_count'] >= MIN_ENV_SENTENCES

    n_cus = len(cu_agg)
    n_true_green = cu_agg['true_verdict'].sum()
    n_pred_green = cu_agg['pred_verdict'].sum()
    print(f"\n  eMASCO CUs in test set : {n_cus}")
    print(f"  True GREEN            : {n_true_green}")
    print(f"  Predicted GREEN        : {n_pred_green}")

    if n_true_green > 0 or n_pred_green > 0:
        cu_acc  = accuracy_score(cu_agg['true_verdict'], cu_agg['pred_verdict'])
        cu_prec = precision_score(cu_agg['true_verdict'], cu_agg['pred_verdict'], zero_division=0)
        cu_rec  = recall_score(cu_agg['true_verdict'], cu_agg['pred_verdict'], zero_division=0)
        print(f"\n  CU-level Accuracy  : {cu_acc:.4f} ({cu_acc*100:.1f}%)")
        print(f"  CU-level Precision : {cu_prec:.4f}")
        print(f"  CU-level Recall    : {cu_rec:.4f}")
    else:
        print("\n  No true or predicted GREEN CUs in this eMASCO slice — cannot compute precision/recall.")

    # ── Save ───────────────────────────────────────────────────────────────
    os.makedirs(OUTPUTS_DIR, exist_ok=True)
    with open(OUTPUTS_DIR + 'emasco_evaluation_report.txt', 'w', encoding='utf-8') as f:
        f.write("eMASCO-SPECIFIC EVALUATION REPORT\n" + "="*60 + "\n\n")
        f.write(f"Test composition: {n_emasco} eMASCO / {n_noss} NOSS (of {len(test_meta)} total)\n\n")
        f.write(f"Sentence-level accuracy (eMASCO)   : {acc:.4f}\n")
        f.write(f"Sentence-level macro F1 (eMASCO)   : {macro_f1_emasco:.4f}\n")
        f.write(f"Sentence-level accuracy (whole set): {acc_all:.4f}\n")
        f.write(f"Sentence-level macro F1 (whole set): {macro_f1_all:.4f}\n\n")
        f.write(classification_report(y_emasco, pred_emasco, target_names=le.classes_, zero_division=0))
        f.write(f"\nCU-level (eMASCO only, n={n_cus} CUs, avg 3.26 sentences/CU):\n")
        f.write(f"  True GREEN: {n_true_green} | Predicted GREEN: {n_pred_green}\n")

    cu_agg.to_csv(OUTPUTS_DIR + 'emasco_cu_verdict_results.csv', index=False)
    print(f"\n  Saved:")
    print(f"    {OUTPUTS_DIR}emasco_evaluation_report.txt")
    print(f"    {OUTPUTS_DIR}emasco_cu_verdict_results.csv")


if __name__ == '__main__':
    main()
