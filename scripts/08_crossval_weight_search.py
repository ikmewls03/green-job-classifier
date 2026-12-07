"""
08_crossval_weight_search.py — GOV weight search + final cross-validated metrics
                                (replaces the single-run "try 3.0/4.5/6.0" approach)

WHY THIS SCRIPT EXISTS — fixing a real inconsistency
──────────────────────────────────────────────────────
Earlier guidance criticized manually-tuned hyperparameters evaluated on single
runs as architecturally unsound (no variance estimate, no pre-declared
selection rule) — then separately recommended tuning GOV_WEIGHT by trying
3.0/4.5/6.0 and picking by eyeball on ONE run each. That's the exact practice
being criticized. This script is the corrected version:

  SEARCH PHASE  : each candidate weight is evaluated across 3 folds (not 1 run),
                  using a REDUCED epoch budget — cheap enough to search with,
                  not used for the final number.
  SELECTION RULE (declared BEFORE looking at any result): the winning weight is
                  the one maximizing mean macro F1 across search folds, tie-broken
                  by the smallest |GOV precision − GOV recall| gap (not raw GOV F1
                  — this also fixes the circular-selection issue, where checkpoint
                  selection and the tuned hyperparameter were optimizing the same
                  metric).
  FINAL PHASE   : only the winning weight is run through the FULL 5-fold CV at
                  FULL epoch budget (matching 06_train.py exactly), producing the
                  mean ± std you actually report.

ALSO FIXES THE SPLIT LEAKAGE PROBLEM PROPERLY: uses StratifiedGroupKFold, so
every fold is simultaneously CU-safe (no leakage) AND class-balanced (the
plain GroupShuffleSplit used in 05_tokenize_embed_v3.py could hand you a
pathological fold; this can't, by construction).

EXPECTED RUNTIME: this trains many models. Search phase: 3 weights × 3 folds
= 9 reduced-epoch runs. Final phase: 1 weight × 5 folds = 5 full-epoch runs.
On your machine (~15-20 min per full run observed previously, less for reduced
epochs), budget a few hours total. Run this when you can leave it unattended.

USAGE: place in fyp_green_classifier/scripts/, run from project root:
    python fyp_green_classifier/scripts/08_crossval_weight_search.py
"""

import os
import sys
import random
import pickle
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import (Input, Embedding, Bidirectional, LSTM,
                                      Dense, Dropout, SpatialDropout1D,
                                      Concatenate, Layer)
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, Callback
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import f1_score, precision_score, recall_score, accuracy_score
import tensorflow.keras.backend as K

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import LABELLED_FILE, GLOVE_FILE, GROUP_COL, MAX_VOCAB_SIZE, \
    MAX_SEQUENCE_LENGTH, EMBEDDING_DIM, OUTPUTS_DIR, MODELS_DIR

# ── Determinism (matches 06_train.py) ──────────────────────────────────────────
RANDOM_SEED = 42
os.environ['TF_DETERMINISTIC_OPS']   = '1'
os.environ['TF_CUDNN_DETERMINISTIC'] = '1'
os.environ['PYTHONHASHSEED']          = str(RANDOM_SEED)
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)
tf.random.set_seed(RANDOM_SEED)

# ── Architecture hyperparameters (matches 06_train.py exactly) ─────────────────
LSTM_UNITS      = 96
DENSE_UNITS     = 64
SPATIAL_DROPOUT = 0.3
DROPOUT_RATE    = 0.5
BATCH_SIZE      = 32
NUM_CLASSES     = 3
SECTION_DIM     = 5
FOCAL_GAMMA     = 2.0
FOCAL_ALPHA     = 0.25
PHASE1_LR       = 0.0005
PHASE2_LR       = 0.00008

# ── Search vs. final epoch budgets ──────────────────────────────────────────────
SEARCH_WARMUP_EPOCHS   = 8     # reduced from 15 — search phase only
SEARCH_MAX_EPOCHS_P2   = 20    # reduced from 85 — search phase only
FINAL_WARMUP_EPOCHS    = 15    # matches 06_train.py — final phase
FINAL_MAX_EPOCHS_P2    = 85    # matches 06_train.py — final phase

CANDIDATE_GOV_WEIGHTS = [3.0, 4.5, 6.0]
N_SEARCH_FOLDS = 3
N_FINAL_FOLDS  = 5

SECTIONS = ['descriptor', 'work_activities', 'performance_criteria', 'description', 'tasks']


def focal_loss(gamma=FOCAL_GAMMA, alpha=FOCAL_ALPHA):
    def loss_fn(y_true, y_pred):
        y_pred        = tf.clip_by_value(y_pred, 1e-7, 1.0 - 1e-7)
        cross_entropy = -y_true * tf.math.log(y_pred)
        p_t           = tf.reduce_sum(y_true * y_pred, axis=-1, keepdims=True)
        weight        = alpha * tf.pow(1.0 - p_t, gamma)
        return tf.reduce_mean(tf.reduce_sum(weight * cross_entropy, axis=-1))
    loss_fn.__name__ = f'focal_loss_g{gamma}_a{alpha}'
    return loss_fn


class AttentionLayer(Layer):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)

    def build(self, input_shape):
        self.W = self.add_weight('att_weight', shape=(input_shape[-1], 1),
                                  initializer='glorot_uniform', trainable=True)
        self.b = self.add_weight('att_bias', shape=(input_shape[1], 1),
                                  initializer='zeros', trainable=True)
        super().build(input_shape)

    def call(self, x):
        e = K.tanh(K.dot(x, self.W) + self.b)
        a = K.softmax(e, axis=1)
        return K.sum(x * a, axis=1)

    def compute_output_shape(self, input_shape):
        return (input_shape[0], input_shape[-1])


def encode_sections(section_series):
    matrix = np.zeros((len(section_series), SECTION_DIM), dtype='float32')
    for i, sec in enumerate(section_series):
        sec = str(sec).strip().lower()
        if sec in SECTIONS:
            matrix[i, SECTIONS.index(sec)] = 1.0
    return matrix


_glove_cache = {}

def load_glove():
    if 'embeddings_index' not in _glove_cache:
        print("      Loading GloVe (cached after first call)...")
        idx = {}
        with open(GLOVE_FILE, encoding='utf-8') as f:
            for line in f:
                values = line.split()
                idx[values[0]] = np.asarray(values[1:], dtype='float32')
        _glove_cache['embeddings_index'] = idx
    return _glove_cache['embeddings_index']


def prepare_fold_data(df, train_idx, test_idx, le):
    """Tokenize + build embedding matrix independently per fold (fit on this
    fold's train only — no cross-fold vocabulary leakage)."""
    df_train, df_test = df.iloc[train_idx], df.iloc[test_idx]

    X_train_text = df_train['sentence_text'].astype(str).tolist()
    X_test_text  = df_test['sentence_text'].astype(str).tolist()
    y_train = le.transform(df_train['final_label'])
    y_test  = le.transform(df_test['final_label'])
    sec_train = encode_sections(df_train['section'].astype(str).tolist())
    sec_test  = encode_sections(df_test['section'].astype(str).tolist())

    tokenizer = Tokenizer(num_words=MAX_VOCAB_SIZE, oov_token='<OOV>')
    tokenizer.fit_on_texts(X_train_text)
    vocab_size = min(MAX_VOCAB_SIZE, len(tokenizer.word_index) + 1)

    X_train = pad_sequences(tokenizer.texts_to_sequences(X_train_text),
                             maxlen=MAX_SEQUENCE_LENGTH, padding='post', truncating='post')
    X_test  = pad_sequences(tokenizer.texts_to_sequences(X_test_text),
                             maxlen=MAX_SEQUENCE_LENGTH, padding='post', truncating='post')

    embeddings_index = load_glove()
    embedding_matrix = np.zeros((vocab_size, EMBEDDING_DIM), dtype='float32')
    for word, idx in tokenizer.word_index.items():
        if idx >= vocab_size:
            continue
        vec = embeddings_index.get(word)
        if vec is not None:
            embedding_matrix[idx] = vec

    return (X_train, sec_train, y_train), (X_test, sec_test, y_test), embedding_matrix, vocab_size


def build_model(vocab_size, embedding_matrix):
    text_input = Input(shape=(MAX_SEQUENCE_LENGTH,), name='text_input')
    embedding = Embedding(input_dim=vocab_size, output_dim=EMBEDDING_DIM,
                           weights=[embedding_matrix], input_length=MAX_SEQUENCE_LENGTH,
                           trainable=False, name='glove_embedding')(text_input)
    spatial_drop = SpatialDropout1D(SPATIAL_DROPOUT, name='spatial_dropout')(embedding)
    bilstm = Bidirectional(LSTM(LSTM_UNITS, return_sequences=True, name='lstm'), name='bilstm')(spatial_drop)
    attention = AttentionLayer(name='attention')(bilstm)
    section_input = Input(shape=(SECTION_DIM,), name='section_input')
    merged = Concatenate(name='merge_section')([attention, section_input])
    dense = Dense(DENSE_UNITS, activation='relu', name='dense')(merged)
    drop = Dropout(DROPOUT_RATE, name='dropout')(dense)
    outputs = Dense(NUM_CLASSES, activation='softmax', name='output')(drop)
    return Model(inputs=[text_input, section_input], outputs=outputs)


def train_and_evaluate_fold(train_data, test_data, embedding_matrix, vocab_size,
                             gov_weight, warmup_epochs, max_epochs_p2, le, verbose=0):
    """Train one fold's model with the given GOV weight and epoch budget,
    return test-set metrics. Mirrors 06_train.py's two-phase fit exactly,
    just without the F1Callback checkpoint-saving side effects (not needed
    for a search/CV run — we only need the final metric)."""
    X_train, sec_train, y_train = train_data
    X_test, sec_test, y_test = test_data

    y_train_cat = tf.keras.utils.to_categorical(y_train, NUM_CLASSES)

    class_weights = compute_class_weight('balanced', classes=np.unique(y_train), y=y_train)
    class_weight_dict = dict(enumerate(class_weights))
    gov_idx = list(le.classes_).index('GOV')
    class_weight_dict[gov_idx] = gov_weight

    model = build_model(vocab_size, embedding_matrix)
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=PHASE1_LR),
                   loss=focal_loss(), metrics=['accuracy'])

    cb_p1 = [EarlyStopping(monitor='loss', patience=8, restore_best_weights=True, verbose=0),
             ReduceLROnPlateau(monitor='loss', factor=0.5, patience=4, min_lr=1e-6, verbose=0)]
    history_p1 = model.fit([X_train, sec_train], y_train_cat, epochs=warmup_epochs,
                            batch_size=BATCH_SIZE, class_weight=class_weight_dict,
                            callbacks=cb_p1, verbose=verbose)
    p1_epochs_run = len(history_p1.history['loss'])

    model.get_layer('glove_embedding').trainable = True
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=PHASE2_LR),
                   loss=focal_loss(), metrics=['accuracy'])
    cb_p2 = [EarlyStopping(monitor='loss', patience=15, restore_best_weights=True, verbose=0),
             ReduceLROnPlateau(monitor='loss', factor=0.5, patience=6, min_lr=1e-7, verbose=0)]
    model.fit([X_train, sec_train], y_train_cat, initial_epoch=p1_epochs_run,
              epochs=p1_epochs_run + max_epochs_p2, batch_size=BATCH_SIZE,
              class_weight=class_weight_dict, callbacks=cb_p2, verbose=verbose)

    y_pred = np.argmax(model.predict([X_test, sec_test], verbose=0), axis=1)
    env_idx = list(le.classes_).index('ENV')

    metrics = {
        'accuracy': accuracy_score(y_test, y_pred),
        'macro_f1': f1_score(y_test, y_pred, average='macro', zero_division=0),
        'gov_f1': f1_score(y_test, y_pred, average=None, zero_division=0)[gov_idx],
        'gov_precision': precision_score(y_test, y_pred, average=None, zero_division=0)[gov_idx],
        'gov_recall': recall_score(y_test, y_pred, average=None, zero_division=0)[gov_idx],
        'env_recall': recall_score(y_test, y_pred, average=None, zero_division=0)[env_idx],
    }
    K.clear_session()
    return metrics


def run_kfold(df, le, groups, n_folds, gov_weight, warmup_epochs, max_epochs_p2, label):
    skf = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=RANDOM_SEED)
    y_all = le.transform(df['final_label'])
    fold_metrics = []
    for fold_i, (train_idx, test_idx) in enumerate(skf.split(df, y_all, groups)):
        print(f"    [{label}] fold {fold_i+1}/{n_folds}...")
        train_data, test_data, emb_matrix, vocab_size = prepare_fold_data(df, train_idx, test_idx, le)
        m = train_and_evaluate_fold(train_data, test_data, emb_matrix, vocab_size,
                                     gov_weight, warmup_epochs, max_epochs_p2, le)
        print(f"      acc={m['accuracy']:.3f} macroF1={m['macro_f1']:.3f} "
              f"govF1={m['gov_f1']:.3f} envRecall={m['env_recall']:.3f}")
        fold_metrics.append(m)
    return fold_metrics


def summarize(fold_metrics):
    df_m = pd.DataFrame(fold_metrics)
    return df_m.mean(), df_m.std()


def main():
    print("=" * 60)
    print("GOV WEIGHT SEARCH + FINAL CROSS-VALIDATION")
    print("=" * 60)

    df = pd.read_csv(LABELLED_FILE)
    df = df.dropna(subset=['sentence_text', 'final_label', GROUP_COL])
    le = LabelEncoder().fit(df['final_label'])
    groups = df[GROUP_COL].astype(str).values

    # ── SEARCH PHASE ─────────────────────────────────────────────────────────
    print(f"\n[SEARCH] {len(CANDIDATE_GOV_WEIGHTS)} weights × {N_SEARCH_FOLDS} folds, "
          f"reduced epochs ({SEARCH_WARMUP_EPOCHS}+{SEARCH_MAX_EPOCHS_P2})")
    search_results = {}
    for w in CANDIDATE_GOV_WEIGHTS:
        print(f"\n  -- GOV_WEIGHT = {w} --")
        fm = run_kfold(df, le, groups, N_SEARCH_FOLDS, w,
                        SEARCH_WARMUP_EPOCHS, SEARCH_MAX_EPOCHS_P2, f"w={w}")
        mean, std = summarize(fm)
        search_results[w] = {'mean': mean, 'std': std, 'folds': fm}
        print(f"  => mean macro_f1={mean['macro_f1']:.4f}  "
              f"gov_precision={mean['gov_precision']:.3f}  gov_recall={mean['gov_recall']:.3f}  "
              f"|gap|={abs(mean['gov_precision']-mean['gov_recall']):.3f}")

    # ── PRE-DECLARED SELECTION RULE ──────────────────────────────────────────
    # Rule (fixed BEFORE this point in the code, not chosen after seeing results):
    #   1. Maximize mean macro F1 across search folds
    #   2. Tie-break (within 0.01) by smallest |GOV precision - GOV recall| gap
    best_macro = max(r['mean']['macro_f1'] for r in search_results.values())
    candidates = [w for w, r in search_results.items()
                  if r['mean']['macro_f1'] >= best_macro - 0.01]
    winning_weight = min(candidates,
                          key=lambda w: abs(search_results[w]['mean']['gov_precision']
                                             - search_results[w]['mean']['gov_recall']))

    print(f"\n[SELECTION] Winning GOV_WEIGHT = {winning_weight} "
          f"(rule: max macro F1, tie-break min |precision-recall gap|)")

    # ── FINAL PHASE — full folds, full epochs, winning weight only ──────────
    print(f"\n[FINAL] {N_FINAL_FOLDS}-fold CV at GOV_WEIGHT={winning_weight}, "
          f"full epochs ({FINAL_WARMUP_EPOCHS}+{FINAL_MAX_EPOCHS_P2})")
    final_folds = run_kfold(df, le, groups, N_FINAL_FOLDS, winning_weight,
                             FINAL_WARMUP_EPOCHS, FINAL_MAX_EPOCHS_P2, "FINAL")
    final_mean, final_std = summarize(final_folds)

    print("\n" + "=" * 60)
    print("FINAL REPORTABLE RESULT")
    print("=" * 60)
    for metric in ['accuracy', 'macro_f1', 'gov_f1', 'env_recall']:
        print(f"  {metric:15s}: {final_mean[metric]:.4f} ± {final_std[metric]:.4f}")

    os.makedirs(OUTPUTS_DIR, exist_ok=True)
    with open(OUTPUTS_DIR + 'crossval_weight_search_report.txt', 'w') as f:
        f.write("GOV WEIGHT SEARCH + FINAL CROSS-VALIDATION REPORT\n")
        f.write("=" * 60 + "\n\n")
        f.write("Search phase results (3-fold, reduced epochs):\n")
        for w, r in search_results.items():
            f.write(f"  GOV_WEIGHT={w}: macro_f1={r['mean']['macro_f1']:.4f} "
                     f"gov_prec={r['mean']['gov_precision']:.3f} gov_rec={r['mean']['gov_recall']:.3f}\n")
        f.write(f"\nSelected weight: {winning_weight}\n\n")
        f.write(f"Final {N_FINAL_FOLDS}-fold result (full epochs):\n")
        for metric in ['accuracy', 'macro_f1', 'gov_f1', 'env_recall']:
            f.write(f"  {metric}: {final_mean[metric]:.4f} ± {final_std[metric]:.4f}\n")
    print(f"\nSaved: {OUTPUTS_DIR}crossval_weight_search_report.txt")


if __name__ == '__main__':
    main()
