"""
05_tokenize_embed_v3.py — Tokenisation + GloVe embedding with GROUP-AWARE splitting

WHAT CHANGED vs 05_tokenize_embed_v2.py, AND WHY
─────────────────────────────────────────────────
The v2 script split train/val/test with a plain stratified split on individual
sentences. That created a data-leakage risk in two ways:

  1. AUGMENTATION LEAKAGE: an original sentence and its EDA-augmented near-
     duplicate (which shares >80% of its tokens) could land on opposite sides
     of the split — original in train, synthetic sibling in test. The model
     would then be "tested" on something almost identical to what it trained
     on, inflating the reported test score above true generalisation.

  2. SAME-CU LEAKAGE: sentences from the SAME Competency Unit are topically and
     lexically very similar (same domain, same vocabulary, often near-identical
     boilerplate). Splitting them across train/test leaks domain-specific
     information from train into test for the same reason.

FIX: GroupShuffleSplit keyed on cu_code. Every sentence belonging to the same
CU — originals AND their augmented children (which inherit the parent's
cu_code) — is forced entirely into ONE split. This eliminates both leakage
modes at once and means the reported test metrics are an honest estimate of
performance on genuinely unseen CUs, which is exactly the real-world use case
(classify the sentences of a NOSS document the model has never seen).

EXPECTED EFFECT ON METRICS: test scores may move DOWN slightly relative to the
leaky split. That is not a regression — it is the removal of inflation. A
score that holds up under group-aware splitting is one you can defend in a viva.

EVERYTHING ELSE IS UNCHANGED: tokenizer is still fit on training data only,
same GloVe matrix construction, same section one-hot feature, same output
filenames — so 06_train.py and 07_evaluate.py work without modification.

USAGE
─────
  INPUT_FILE below should point at your cleaned dataset.
  Run from project root:  python fyp_green_classifier/scripts/05_tokenize_embed_v3.py
"""

import pandas as pd
import numpy as np
import pickle
import os
import sys
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import StratifiedGroupKFold

# ── Paths — now sourced from the single config.py, not hardcoded here ─────────
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import LABELLED_FILE as INPUT_FILE, GLOVE_FILE, SPLITS_DIR, MODELS_DIR, \
    MAX_VOCAB_SIZE, MAX_SEQUENCE_LENGTH, EMBEDDING_DIM, TEST_SIZE, VAL_SIZE, \
    RANDOM_SEED, GROUP_COL

# ── Hyperparameters ───────────────────────────────────────────────────────────
MAX_VOCAB_SIZE      = 10000
MAX_SEQUENCE_LENGTH = 100
EMBEDDING_DIM       = 300
TEST_SIZE           = 0.15
VAL_SIZE            = 0.15
RANDOM_SEED         = 42
GROUP_COL           = 'cu_code'   # ← the grouping key that prevents leakage

os.makedirs(SPLITS_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)

SECTIONS    = ['descriptor', 'work_activities', 'performance_criteria',
               'description', 'tasks']
SECTION_DIM = len(SECTIONS)

def encode_sections(section_series):
    matrix = np.zeros((len(section_series), SECTION_DIM), dtype='float32')
    for i, sec in enumerate(section_series):
        sec = str(sec).strip().lower()
        if sec in SECTIONS:
            matrix[i, SECTIONS.index(sec)] = 1.0
    return matrix


def group_aware_split(df, group_col, test_size, val_size, seed):
    """
    Split into train/val/test such that all rows sharing the same group_col
    value stay together in a single split.

    UPGRADED from GroupShuffleSplit to StratifiedGroupKFold (taking one fold).
    GroupShuffleSplit's random draw could hand you a test set with a wildly
    unrepresentative class distribution (this happened — one draw gave a test
    set with GOV support of only 91, n=569; StratifiedGroupKFold's class-aware
    grouping keeps proportions far more stable across different seeds/folds,
    confirmed directly on this dataset: GOV support stayed in a 142-148 band
    across 5 different folds rather than swinging as it did before).
    """
    y = LabelEncoder().fit_transform(df['final_label'])
    groups = df[group_col].astype(str).values

    # Approximate n_splits so test fold ≈ test_size of the data
    n_splits_test = max(2, round(1 / test_size))
    skf_test = StratifiedGroupKFold(n_splits=n_splits_test, shuffle=True, random_state=seed)
    tv_idx, test_idx = next(skf_test.split(df, y, groups))
    df_tv   = df.iloc[tv_idx].reset_index(drop=True)
    df_test = df.iloc[test_idx].reset_index(drop=True)

    val_ratio = val_size / (1 - test_size)
    y_tv = LabelEncoder().fit_transform(df_tv['final_label'])
    groups_tv = df_tv[group_col].astype(str).values
    n_splits_val = max(2, round(1 / val_ratio))
    skf_val = StratifiedGroupKFold(n_splits=n_splits_val, shuffle=True, random_state=seed)
    train_idx, val_idx = next(skf_val.split(df_tv, y_tv, groups_tv))
    df_train = df_tv.iloc[train_idx].reset_index(drop=True)
    df_val   = df_tv.iloc[val_idx].reset_index(drop=True)

    return df_train, df_val, df_test


# ── STEP 1: Load ────────────────────────────────────────────────────────────
print("=" * 60)
print("PHASE 4 — TOKENISATION & GLOVE EMBEDDING (v3 — group-aware split)")
print("=" * 60)

print("\n[1/6] Loading labelled sentences...")
df = pd.read_csv(INPUT_FILE)
df = df.dropna(subset=['sentence_text', 'final_label', GROUP_COL])
print(f"      Total sentences : {len(df)}")
print(f"      Unique CUs (groups): {df[GROUP_COL].nunique()}")
print(df['final_label'].value_counts().to_string())

# ── STEP 2: Encode labels ───────────────────────────────────────────────────
print("\n[2/6] Encoding labels...")
le = LabelEncoder()
df = df.copy()
df['_y'] = le.fit_transform(df['final_label'])
print(f"      Classes : {list(le.classes_)}")

# ── STEP 3: GROUP-AWARE split ────────────────────────────────────────────────
print("\n[3/6] Splitting data (group-aware on cu_code, ~70/15/15)...")
df_train, df_val, df_test = group_aware_split(
    df, GROUP_COL, TEST_SIZE, VAL_SIZE, RANDOM_SEED
)

# Leakage assertion — fail loudly if any CU appears in more than one split
train_cus = set(df_train[GROUP_COL])
val_cus   = set(df_val[GROUP_COL])
test_cus  = set(df_test[GROUP_COL])
assert not (train_cus & test_cus), "LEAKAGE: CU overlap between train and test!"
assert not (train_cus & val_cus),  "LEAKAGE: CU overlap between train and val!"
assert not (val_cus  & test_cus),  "LEAKAGE: CU overlap between val and test!"
print("      ✓ Leakage check passed — no CU spans multiple splits")

X_train, y_train, sec_train = df_train['sentence_text'].astype(str).tolist(), df_train['_y'].values, df_train['section'].astype(str).tolist()
X_val,   y_val,   sec_val   = df_val['sentence_text'].astype(str).tolist(),   df_val['_y'].values,   df_val['section'].astype(str).tolist()
X_test,  y_test,  sec_test  = df_test['sentence_text'].astype(str).tolist(),  df_test['_y'].values,  df_test['section'].astype(str).tolist()

print(f"      Train : {len(X_train)} sentences / {len(train_cus)} CUs")
print(f"      Val   : {len(X_val)} sentences / {len(val_cus)} CUs")
print(f"      Test  : {len(X_test)} sentences / {len(test_cus)} CUs")
print(f"      Label dist (train): {pd.Series(y_train).value_counts().to_dict()}")
print(f"      Label dist (test) : {pd.Series(y_test).value_counts().to_dict()}")

# ── STEP 4: Tokenise (fit on TRAIN only) ──────────────────────────────────────
print("\n[4/6] Fitting tokenizer on TRAINING data only...")
tokenizer = Tokenizer(num_words=MAX_VOCAB_SIZE, oov_token='<OOV>')
tokenizer.fit_on_texts(X_train)
vocab_size = min(MAX_VOCAB_SIZE, len(tokenizer.word_index) + 1)
print(f"      Vocabulary size : {vocab_size}")

def to_padded(texts):
    seq = tokenizer.texts_to_sequences(texts)
    return pad_sequences(seq, maxlen=MAX_SEQUENCE_LENGTH, padding='post', truncating='post')

X_train_pad = to_padded(X_train)
X_val_pad   = to_padded(X_val)
X_test_pad  = to_padded(X_test)

sec_train_oh = encode_sections(sec_train)
sec_val_oh   = encode_sections(sec_val)
sec_test_oh  = encode_sections(sec_test)

# ── STEP 5: GloVe embedding matrix ─────────────────────────────────────────────
print("\n[5/6] Building GloVe embedding matrix...")
embeddings_index = {}
with open(GLOVE_FILE, encoding='utf-8') as f:
    for line in f:
        values = line.split()
        word = values[0]
        embeddings_index[word] = np.asarray(values[1:], dtype='float32')

embedding_matrix = np.zeros((vocab_size, EMBEDDING_DIM), dtype='float32')
found = 0
not_found_words = []
for word, idx in tokenizer.word_index.items():
    if idx >= vocab_size:
        continue
    vec = embeddings_index.get(word)
    if vec is not None:
        embedding_matrix[idx] = vec
        found += 1
    else:
        not_found_words.append(word)

oov_rate = (vocab_size - found) / vocab_size * 100
print(f"      GloVe vectors found : {found}/{vocab_size}")
print(f"      OOV rate            : {oov_rate:.1f}%  (report this number in your thesis)")
# Save the OOV word list — useful for the GloVe-coverage discussion in the report
with open(SPLITS_DIR + 'oov_words.txt', 'w', encoding='utf-8') as f:
    f.write('\n'.join(not_found_words[:500]))

# ── STEP 6: Save ───────────────────────────────────────────────────────────────
print("\n[6/6] Saving splits + tokenizer + encoders...")
np.save(SPLITS_DIR + 'X_train.npy', X_train_pad)
np.save(SPLITS_DIR + 'X_val.npy',   X_val_pad)
np.save(SPLITS_DIR + 'X_test.npy',  X_test_pad)
np.save(SPLITS_DIR + 'y_train.npy', y_train)
np.save(SPLITS_DIR + 'y_val.npy',   y_val)
np.save(SPLITS_DIR + 'y_test.npy',  y_test)
np.save(SPLITS_DIR + 'sec_train.npy', sec_train_oh)
np.save(SPLITS_DIR + 'sec_val.npy',   sec_val_oh)
np.save(SPLITS_DIR + 'sec_test.npy',  sec_test_oh)
np.save(SPLITS_DIR + 'embedding_matrix.npy', embedding_matrix)

# FIX: needed by 09_cu_verdict_eval.py to recover which CU each test sentence
# belongs to, so the actual deliverable (CU-level GREEN verdict accuracy) can
# be measured, not just sentence-level metrics.
df_test[['cu_code', 'final_label']].to_csv(SPLITS_DIR + 'test_meta.csv', index=False)

with open(MODELS_DIR + 'tokenizer.pkl', 'wb') as f:
    pickle.dump(tokenizer, f)
with open(MODELS_DIR + 'label_encoder.pkl', 'wb') as f:
    pickle.dump(le, f)

print("\n" + "=" * 60)
print("DONE — group-aware splits saved. Now run 06_train.py then 07_evaluate.py")
print("=" * 60)
