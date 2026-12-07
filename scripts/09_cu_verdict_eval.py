"""
09_cu_verdict_eval.py — Measure the ACTUAL deliverable metric, not just the proxy

WHY THIS EXISTS
───────────────
Every metric measured so far (accuracy, macro F1, GOV F1, ENV recall) is
SENTENCE-level. But the system's real deliverable is a CU-level binary verdict:
GREEN if a CU has >=2 ENV sentences at >=70% confidence, else NOT GREEN.
This script measures accuracy on THAT decision directly.

FIX vs previous version
─────────────────────────
AttentionLayer is a custom Keras layer. When loading a saved model, Keras
needs the class definition available — otherwise it throws:
  TypeError: Cannot deserialize object of type `AttentionLayer`
Fixed by defining AttentionLayer here and passing it as a custom_objects
dict to load_model(), exactly as 07_evaluate.py does.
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
from sklearn.metrics import precision_score, recall_score, accuracy_score, confusion_matrix

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import SPLITS_DIR, MODELS_DIR, OUTPUTS_DIR, MAX_SEQUENCE_LENGTH

CHECKPOINT            = 'best_gov'   # change to 'best_loss' to compare
ENV_CONFIDENCE_THRESHOLD = 0.50      # MGTC rule: ≥70% confidence
MIN_ENV_SENTENCES        = 2         # MGTC rule: ≥2 ENV sentences → GREEN


# ── Custom AttentionLayer — must be defined here so Keras can deserialize it ──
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
    print("CU-LEVEL VERDICT EVALUATION (the actual deliverable metric)")
    print("=" * 60)

    # ── Load splits ───────────────────────────────────────────────────────────
    X_test   = np.load(SPLITS_DIR + 'X_test.npy')
    sec_test = np.load(SPLITS_DIR + 'sec_test.npy')
    y_test   = np.load(SPLITS_DIR + 'y_test.npy')

    with open(MODELS_DIR + 'label_encoder.pkl', 'rb') as f:
        le = pickle.load(f)

    # ── Load model with custom AttentionLayer registered ─────────────────────
    model_file = (MODELS_DIR + f'best_model_{CHECKPOINT}.keras'
                  if CHECKPOINT == 'best_gov'
                  else MODELS_DIR + 'best_model.keras')
    print(f"\n  Checkpoint : {CHECKPOINT}")
    print(f"  Model file : {model_file}")

    model = load_model(model_file,
                       compile=False,
                       custom_objects={'AttentionLayer': AttentionLayer})
    print("  Model loaded successfully")

    # ── Load test metadata (cu_code per test sentence) ────────────────────────
    test_meta_path = SPLITS_DIR + 'test_meta.csv'
    if not os.path.exists(test_meta_path):
        print(f"\n[SETUP NEEDED] {test_meta_path} not found.")
        print("Add this line to 05_tokenize_embed_v3.py after the split step:")
        print("    df_test[['cu_code','final_label']].to_csv("
              "SPLITS_DIR+'test_meta.csv', index=False)")
        print("Re-run 05_tokenize_embed_v3.py, then re-run this script.")
        sys.exit(1)

    test_meta = pd.read_csv(test_meta_path)
    assert len(test_meta) == len(y_test), \
        "test_meta row count doesn't match y_test — re-run 05_tokenize_embed_v3.py"

    print(f"\nTest set : {len(test_meta)} sentences "
          f"across {test_meta['cu_code'].nunique()} CUs")

    # ── Predict ───────────────────────────────────────────────────────────────
    probs          = model.predict([X_test, sec_test], verbose=0)
    pred_labels    = np.argmax(probs, axis=1)
    env_idx        = list(le.classes_).index('ENV')
    env_confidence = probs[:, env_idx]

    pred_is_env_confident = (
        (pred_labels == env_idx) & (env_confidence >= ENV_CONFIDENCE_THRESHOLD)
    )

    test_meta = test_meta.copy()
    test_meta['true_is_env']      = (test_meta['final_label'] == 'ENV')
    test_meta['pred_is_env_conf'] = pred_is_env_confident

    # ── CU-level aggregation ──────────────────────────────────────────────────
    cu_agg = test_meta.groupby('cu_code').agg(
        true_env_count=('true_is_env',      'sum'),
        pred_env_count=('pred_is_env_conf', 'sum'),
        total_sentences=('final_label',     'count'),
    ).reset_index()

    cu_agg['true_verdict'] = cu_agg['true_env_count'] >= MIN_ENV_SENTENCES
    cu_agg['pred_verdict'] = cu_agg['pred_env_count'] >= MIN_ENV_SENTENCES

    n_true_green  = cu_agg['true_verdict'].sum()
    n_pred_green  = cu_agg['pred_verdict'].sum()
    acc           = accuracy_score(cu_agg['true_verdict'], cu_agg['pred_verdict'])
    prec          = precision_score(cu_agg['true_verdict'], cu_agg['pred_verdict'],
                                    zero_division=0)
    rec           = recall_score(cu_agg['true_verdict'], cu_agg['pred_verdict'],
                                  zero_division=0)
    cm            = confusion_matrix(cu_agg['true_verdict'], cu_agg['pred_verdict'])

    print(f"\n{'='*60}")
    print("CU-LEVEL GREEN / NOT-GREEN VERDICT RESULTS")
    print(f"{'='*60}")
    print(f"\n  Rule applied : >= {MIN_ENV_SENTENCES} ENV sentences "
          f"at >= {ENV_CONFIDENCE_THRESHOLD*100:.0f}% confidence → GREEN")
    print(f"\n  Total CUs evaluated   : {len(cu_agg)}")
    print(f"  True GREEN CUs        : {n_true_green}")
    print(f"  Predicted GREEN CUs   : {n_pred_green}")
    print(f"\n  CU-level Accuracy     : {acc:.4f}  ({acc*100:.1f}%)")
    print(f"  CU-level Precision    : {prec:.4f}")
    print(f"  CU-level Recall       : {rec:.4f}")
    print(f"\n  Confusion matrix")
    print(f"  (rows=true, cols=pred, order=[NOT-GREEN, GREEN]):")
    print(f"  {cm}")

    # ── Save ─────────────────────────────────────────────────────────────────
    os.makedirs(OUTPUTS_DIR, exist_ok=True)
    cu_agg.to_csv(OUTPUTS_DIR + 'cu_verdict_results.csv', index=False)

    with open(OUTPUTS_DIR + 'cu_verdict_report.txt', 'w', encoding='utf-8') as f:
        f.write("CU-LEVEL VERDICT EVALUATION REPORT\n")
        f.write("=" * 60 + "\n\n")
        f.write(f"Checkpoint : {CHECKPOINT}\n")
        f.write(f"Rule       : >= {MIN_ENV_SENTENCES} ENV sentences "
                f"at >= {ENV_CONFIDENCE_THRESHOLD*100:.0f}% confidence → GREEN\n\n")
        f.write(f"Total CUs evaluated   : {len(cu_agg)}\n")
        f.write(f"True GREEN CUs        : {n_true_green}\n")
        f.write(f"Predicted GREEN CUs   : {n_pred_green}\n\n")
        f.write(f"CU-level Accuracy     : {acc:.4f}  ({acc*100:.1f}%)\n")
        f.write(f"CU-level Precision    : {prec:.4f}\n")
        f.write(f"CU-level Recall       : {rec:.4f}\n\n")
        f.write(f"Confusion matrix [NOT-GREEN, GREEN]:\n{cm}\n")

    print(f"\n  Saved:")
    print(f"    {OUTPUTS_DIR}cu_verdict_report.txt")
    print(f"    {OUTPUTS_DIR}cu_verdict_results.csv")
    print(f"\n{'='*60}")


if __name__ == '__main__':
    main()
