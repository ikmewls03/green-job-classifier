"""
14_crossval_v6_confirm.py — Fast v6 validation at the ALREADY-VALIDATED weight

WHY THIS SCRIPT EXISTS (vs. re-running the full search)
──────────────────────────────────────────────────────────
GOV_WEIGHT=6.0 already won a proper, pre-declared 3-weight search on v5 —
see crossval_weight_search_report.txt. Re-running that full search on v6
would cost ~14 model trainings (a search phase + a confirm phase), most of
a day. Since v6 only added 255 rows / 10 new CUs to a 380-CU dataset (a
~2.6% change), it is very unlikely the optimal weight shifts. This script
skips the search entirely and runs ONLY the final phase — 5 folds, full
epoch budget, fixed GOV_WEIGHT=6.0 — directly on v6. That's 5 trainings
instead of 14: roughly 1.5-2 hours instead of half a day.

WHAT THIS ANSWERS
───────────────────
Does the v6 (Wave-2-augmented) dataset produce a real, stable improvement
over v5's cross-validated result — specifically on ENV recall and CU-level
recall, the two numbers Wave 2 targeted? This gives you a genuine 5-fold
mean ± std for v6, directly comparable to v5's:

    v5 (already have): 80.0% ± 1.0% acc | 0.771 ± 0.015 macroF1 |
                        0.689 ± 0.040 govF1 | 74.6% ± 3.76% ENV recall

APPLY THE PRE-DECLARED DECISION RULE (from the master prompt) once this
finishes: if v6's ENV recall / CU-recall improves over v5 -> v6 becomes
canonical, write it up as targeted remediation. If not -> keep v5 as
reported, document Wave 2 as "attempted, did not resolve" -- still a
legitimate, honest finding.

PROGRESS VISIBILITY: every epoch prints live (verbose=1) -- you will NOT
be staring at a silent terminal. Each fold prints a Phase 1 / Phase 2
header before training starts, and a result line when the fold finishes.

BEFORE RUNNING -- back up your current deployed model:
    xcopy fyp_green_classifier\\models fyp_green_classifier\\backup_v6_deployed\\models /E /I
    xcopy fyp_green_classifier\\data\\splits fyp_green_classifier\\backup_v6_deployed\\splits /E /I
This script does NOT touch those folders directly, but it's good practice
before any further experimentation -- protects your current demo checkpoint.

USAGE: place in fyp_green_classifier/scripts/, confirm config.py points at
sentences_labelled_v6_final.csv, then run:
    python fyp_green_classifier/scripts/14_crossval_v6_confirm.py
"""

import os
import sys
import random
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import (Input, Embedding, Bidirectional, LSTM,
                                      Dense, Dropout, SpatialDropout1D,
                                      Concatenate, Layer)
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import f1_score, precision_score, recall_score, accuracy_score
import tensorflow.keras.backend as K

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import LABELLED_FILE, GLOVE_FILE, GROUP_COL, MAX_VOCAB_SIZE, \
    MAX_SEQUENCE_LENGTH, EMBEDDING_DIM, OUTPUTS_DIR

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

# ── Fixed, already-validated weight -- NO search phase ─────────────────────────
GOV_WEIGHT       = 6.0    # validated winner from the v5 pre-declared search
N_FOLDS          = 5
WARMUP_EPOCHS    = 15     # matches 06_train.py Phase 1 budget
MAX_EPOCHS_P2    = 85     # matches 06_train.py Phase 2 budget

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
                             gov_weight, warmup_epochs, max_epochs_p2, le, fold_label=""):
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

    # Phase 1 -- per-epoch progress prints live (verbose=1)
    print(f"\n      {fold_label} Phase 1 (frozen GloVe, up to {warmup_epochs} epochs)...")
    cb_p1 = [EarlyStopping(monitor='loss', patience=8, restore_best_weights=True, verbose=0),
             ReduceLROnPlateau(monitor='loss', factor=0.5, patience=4, min_lr=1e-6, verbose=0)]
    history_p1 = model.fit([X_train, sec_train], y_train_cat, epochs=warmup_epochs,
                            batch_size=BATCH_SIZE, class_weight=class_weight_dict,
                            callbacks=cb_p1, verbose=1)
    p1_epochs_run = len(history_p1.history['loss'])

    # Phase 2 -- per-epoch progress prints live (verbose=1)
    model.get_layer('glove_embedding').trainable = True
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=PHASE2_LR),
                   loss=focal_loss(), metrics=['accuracy'])
    print(f"      {fold_label} Phase 2 (GloVe unfrozen, up to {max_epochs_p2} epochs)...")
    cb_p2 = [EarlyStopping(monitor='loss', patience=15, restore_best_weights=True, verbose=0),
             ReduceLROnPlateau(monitor='loss', factor=0.5, patience=6, min_lr=1e-7, verbose=0)]
    model.fit([X_train, sec_train], y_train_cat, initial_epoch=p1_epochs_run,
              epochs=p1_epochs_run + max_epochs_p2, batch_size=BATCH_SIZE,
              class_weight=class_weight_dict, callbacks=cb_p2, verbose=1)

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


def main():
    print("=" * 60)
    print("v6 CONFIRMATION RUN -- fixed GOV_WEIGHT=6.0, 5-fold CV only")
    print("(no search phase -- weight already validated on v5)")
    print("=" * 60)

    print(f"\nInput dataset: {LABELLED_FILE}")
    df = pd.read_csv(LABELLED_FILE)
    df = df.dropna(subset=['sentence_text', 'final_label', GROUP_COL])
    print(f"  {len(df)} sentences, {df[GROUP_COL].nunique()} CUs")
    if 'v6' not in LABELLED_FILE and '3816' not in str(len(df)):
        print(f"\n  [CHECK] This doesn't look like v6_final (expected ~3,816 rows).")
        print(f"  Confirm config.py's LABELLED_FILE points at sentences_labelled_v6_final.csv")
        print(f"  before trusting this run's result. Continuing anyway...\n")

    le = LabelEncoder().fit(df['final_label'])
    groups = df[GROUP_COL].astype(str).values
    y_all = le.transform(df['final_label'])

    skf = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_SEED)
    fold_metrics = []

    for fold_i, (train_idx, test_idx) in enumerate(skf.split(df, y_all, groups)):
        fold_label = f"[fold {fold_i+1}/{N_FOLDS}]"
        print(f"\n{'='*60}\n{fold_label} starting -- "
              f"train={len(train_idx)} test={len(test_idx)}\n{'='*60}")
        train_data, test_data, emb_matrix, vocab_size = prepare_fold_data(df, train_idx, test_idx, le)
        m = train_and_evaluate_fold(train_data, test_data, emb_matrix, vocab_size,
                                     GOV_WEIGHT, WARMUP_EPOCHS, MAX_EPOCHS_P2, le,
                                     fold_label=fold_label)
        print(f"\n      {fold_label} RESULT: acc={m['accuracy']:.3f} "
              f"macroF1={m['macro_f1']:.3f} govF1={m['gov_f1']:.3f} "
              f"envRecall={m['env_recall']:.3f}")
        fold_metrics.append(m)

    df_m = pd.DataFrame(fold_metrics)
    mean, std = df_m.mean(), df_m.std()

    print("\n" + "=" * 60)
    print("v6 FINAL REPORTABLE RESULT (5-fold, GOV_WEIGHT=6.0)")
    print("=" * 60)
    for metric in ['accuracy', 'macro_f1', 'gov_f1', 'env_recall']:
        print(f"  {metric:15s}: {mean[metric]:.4f} +/- {std[metric]:.4f}")

    print("\n" + "-" * 60)
    print("COMPARISON AGAINST v5 (already-reported headline numbers)")
    print("-" * 60)
    v5 = {'accuracy': 0.8000, 'macro_f1': 0.7709, 'gov_f1': 0.6890, 'env_recall': 0.7460}
    for metric in ['accuracy', 'macro_f1', 'gov_f1', 'env_recall']:
        delta = mean[metric] - v5[metric]
        arrow = "UP (improved)" if delta > 0.005 else ("DOWN (worse)" if delta < -0.005 else "SAME")
        print(f"  {metric:15s}: v5={v5[metric]:.4f}  v6={mean[metric]:.4f}  "
              f"delta={delta:+.4f}  {arrow}")

    print("\n  Apply the pre-declared decision rule now:")
    print("  If v6 ENV recall / macro F1 clearly improved -> v6 becomes canonical.")
    print("  If not -> keep v5 as reported; document Wave 2 as 'attempted, did not")
    print("  resolve' in Limitations. Either outcome is a legitimate finding.")

    os.makedirs(OUTPUTS_DIR, exist_ok=True)
    with open(OUTPUTS_DIR + 'crossval_v6_confirm_report.txt', 'w') as f:
        f.write("v6 CONFIRMATION RUN REPORT\n" + "=" * 60 + "\n\n")
        f.write(f"GOV_WEIGHT (fixed, pre-validated): {GOV_WEIGHT}\n")
        f.write(f"Folds: {N_FOLDS} | Dataset: {LABELLED_FILE}\n\n")
        f.write("v6 result (mean +/- std):\n")
        for metric in ['accuracy', 'macro_f1', 'gov_f1', 'env_recall']:
            f.write(f"  {metric}: {mean[metric]:.4f} +/- {std[metric]:.4f}\n")
        f.write("\nComparison vs v5:\n")
        for metric in ['accuracy', 'macro_f1', 'gov_f1', 'env_recall']:
            delta = mean[metric] - v5[metric]
            f.write(f"  {metric}: v5={v5[metric]:.4f} v6={mean[metric]:.4f} delta={delta:+.4f}\n")
        f.write("\nPer-fold detail:\n")
        f.write(df_m.to_string())

    print(f"\nSaved: {OUTPUTS_DIR}crossval_v6_confirm_report.txt")


if __name__ == '__main__':
    main()
