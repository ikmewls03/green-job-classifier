"""
06_train_v6_final.py — BiLSTM + Attention + Section + GloVe Fine-tuning

FIX vs previous version:
  Calling model.compile() inside a Keras callback resets train_function=None,
  crashing the next epoch regardless of which callback hook is used.
  Solution: two separate model.fit() calls instead of one.
    Phase 1 fit(): GloVe frozen,   LR=0.0005, epochs 1–WARMUP
    Phase 2 fit(): GloVe unfrozen, LR=0.00008, epochs WARMUP+1–MAX
  This is the standard Keras pattern for fine-tuning pretrained layers.

IMPROVEMENTS OVER v5:
  [1] All v5 improvements (focal loss, determinism, F1 callback, dual checkpoints)
  [2] GloVe fine-tuning via two-phase fit() — domain adaptation for NOSS vocab
  [3] LSTM units: 64 → 96
  [4] GOV weight: 8.0x → 6.0x (validated by cross-val weight search)
  [5] Two-phase LR: 0.0005 → 0.00008 after unfreeze
"""

import os
import random
import numpy as np
import pickle
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import (Input, Embedding, Bidirectional, LSTM,
                                     Dense, Dropout, SpatialDropout1D,
                                     Concatenate, Layer)
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, Callback
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import f1_score
import tensorflow.keras.backend as K

# ── Determinism ────────────────────────────────────────────────────────────────
RANDOM_SEED = 42
os.environ['TF_DETERMINISTIC_OPS']   = '1'
os.environ['TF_CUDNN_DETERMINISTIC'] = '1'
os.environ['PYTHONHASHSEED']          = str(RANDOM_SEED)
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)
tf.random.set_seed(RANDOM_SEED)

# ── Paths ──────────────────────────────────────────────────────────────────────
SPLITS_DIR  = 'fyp_green_classifier/data/splits/'
MODELS_DIR  = 'fyp_green_classifier/models/'
OUTPUTS_DIR = 'fyp_green_classifier/outputs/'
os.makedirs(OUTPUTS_DIR, exist_ok=True)

# ── Hyperparameters ────────────────────────────────────────────────────────────
MAX_SEQUENCE_LENGTH = 100
EMBEDDING_DIM       = 300
SECTION_DIM         = 5
LSTM_UNITS          = 96       # increased from 64
DENSE_UNITS         = 64
SPATIAL_DROPOUT     = 0.3
DROPOUT_RATE        = 0.5
BATCH_SIZE          = 32
NUM_CLASSES         = 3
GOV_WEIGHT          = 6.0     # validated by 08_crossval_weight_search.py — selected via pre-declared rule (max macro F1, tie-break min precision-recall gap)

# ── Two-phase schedule ─────────────────────────────────────────────────────────
WARMUP_EPOCHS  = 15            # Phase 1: GloVe frozen
MAX_EPOCHS_P2  = 85            # Phase 2: GloVe unfrozen (total budget = 100)
PATIENCE_P1    = 8             # early stop patience for Phase 1
PATIENCE_P2    = 15            # more patience for Phase 2 (fine-tuning is slower)
PHASE1_LR      = 0.0005
PHASE2_LR      = 0.00008       # 6× lower to prevent catastrophic forgetting

# ── Focal Loss ─────────────────────────────────────────────────────────────────
FOCAL_GAMMA = 2.0
FOCAL_ALPHA = 0.25

def focal_loss(gamma=FOCAL_GAMMA, alpha=FOCAL_ALPHA):
    def loss_fn(y_true, y_pred):
        y_pred        = tf.clip_by_value(y_pred, 1e-7, 1.0 - 1e-7)
        cross_entropy = -y_true * tf.math.log(y_pred)
        p_t           = tf.reduce_sum(y_true * y_pred, axis=-1, keepdims=True)
        weight        = alpha * tf.pow(1.0 - p_t, gamma)
        return tf.reduce_mean(tf.reduce_sum(weight * cross_entropy, axis=-1))
    loss_fn.__name__ = f'focal_loss_g{gamma}_a{alpha}'
    return loss_fn


# ── F1 Callback ────────────────────────────────────────────────────────────────
class F1Callback(Callback):
    """
    Tracks val Macro F1 and GOV F1 each epoch.
    Saves best_gov checkpoint when GOV F1 improves.
    Persists history across both Phase 1 and Phase 2 fit() calls.
    """
    def __init__(self, val_inputs, val_labels, label_encoder,
                 model_path, warmup_epochs):
        super().__init__()
        self.val_inputs       = val_inputs
        self.val_labels       = val_labels
        self.le               = label_encoder
        self.model_path       = model_path
        self.warmup_epochs    = warmup_epochs
        self.gov_idx          = list(label_encoder.classes_).index('GOV')
        self.best_gov_f1      = 0.0
        self.best_macro_f1    = 0.0
        self.gov_f1_history   = []
        self.macro_f1_history = []

    def on_epoch_end(self, epoch, logs=None):
        y_pred_probs = self.model.predict(self.val_inputs, verbose=0)
        y_pred       = np.argmax(y_pred_probs, axis=1)

        macro_f1 = f1_score(self.val_labels, y_pred, average='macro',   zero_division=0)
        gov_f1   = f1_score(self.val_labels, y_pred, average=None,      zero_division=0)[self.gov_idx]

        self.gov_f1_history.append(gov_f1)
        self.macro_f1_history.append(macro_f1)

        # epoch is absolute (initial_epoch carries over in Phase 2)
        phase        = 'P1-frozen' if epoch < self.warmup_epochs else 'P2-tuning'
        gov_marker   = ' ← BEST GOV F1'   if gov_f1   > self.best_gov_f1   else ''
        macro_marker = ' ← BEST MACRO F1' if macro_f1 > self.best_macro_f1 else ''

        if gov_f1 > self.best_gov_f1:
            self.best_gov_f1 = gov_f1
            self.model.save(self.model_path.replace('.keras', '_best_gov.keras'))

        if macro_f1 > self.best_macro_f1:
            self.best_macro_f1 = macro_f1

        print(f"         [{phase}] macro_f1={macro_f1:.4f}{macro_marker}  |  "
              f"gov_f1={gov_f1:.4f}{gov_marker}")


# ── AttentionLayer ─────────────────────────────────────────────────────────────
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


# ── STEP 1: Load data ──────────────────────────────────────────────────────────
print("=" * 60)
print("PHASE 5 — BiLSTM + ATTENTION + SECTION (v6 — GloVe Fine-tune)")
print("=" * 60)
print("\nImprovements over v5:")
print(f"  [1] All v5 improvements (focal loss, determinism, F1 callback)")
print(f"  [2] GloVe fine-tuning via two-phase fit() — no mid-train compile crash")
print(f"  [3] LSTM units: 64 → {LSTM_UNITS}")
print(f"  [4] GOV weight: 8.0x → {GOV_WEIGHT}x")
print(f"  [5] Phase 1 LR={PHASE1_LR} → Phase 2 LR={PHASE2_LR}")

print("\n[1/6] Loading data splits...")
X_train          = np.load(SPLITS_DIR + 'X_train.npy')
X_val            = np.load(SPLITS_DIR + 'X_val.npy')
y_train          = np.load(SPLITS_DIR + 'y_train.npy')
y_val            = np.load(SPLITS_DIR + 'y_val.npy')
sec_train        = np.load(SPLITS_DIR + 'sec_train.npy')
sec_val          = np.load(SPLITS_DIR + 'sec_val.npy')
embedding_matrix = np.load(SPLITS_DIR + 'embedding_matrix.npy')

with open(MODELS_DIR + 'label_encoder.pkl', 'rb') as f:
    le = pickle.load(f)

vocab_size = embedding_matrix.shape[0]
print(f"      X_train  : {X_train.shape}")
print(f"      Vocab    : {vocab_size}")
print(f"      Classes  : {list(le.classes_)}")

unique, counts = np.unique(y_train, return_counts=True)
print(f"\n      Training class distribution:")
for u, c in zip(unique, counts):
    print(f"        {le.classes_[u]} ({u}): {c} ({c/len(y_train)*100:.1f}%)")


# ── STEP 2: Class weights ──────────────────────────────────────────────────────
print("\n[2/6] Computing class weights...")
class_weights     = compute_class_weight('balanced', classes=np.unique(y_train), y=y_train)
class_weight_dict = dict(enumerate(class_weights))
class_weight_dict[1] = GOV_WEIGHT

for idx, cls in enumerate(le.classes_):
    w    = class_weight_dict[idx]
    note = ' ← manually overridden' if cls == 'GOV' else ''
    print(f"      {cls} ({idx}): {w:.3f}x{note}")


# ── STEP 3: Build model ────────────────────────────────────────────────────────
print("\n[3/6] Building model...")

y_train_cat = tf.keras.utils.to_categorical(y_train, NUM_CLASSES)
y_val_cat   = tf.keras.utils.to_categorical(y_val,   NUM_CLASSES)

text_input   = Input(shape=(MAX_SEQUENCE_LENGTH,), name='text_input')

# GloVe starts FROZEN — unfrozen before Phase 2 fit()
embedding    = Embedding(
    input_dim    = vocab_size,
    output_dim   = EMBEDDING_DIM,
    weights      = [embedding_matrix],
    input_length = MAX_SEQUENCE_LENGTH,
    trainable    = False,
    name         = 'glove_embedding'
)(text_input)

spatial_drop = SpatialDropout1D(SPATIAL_DROPOUT, name='spatial_dropout')(embedding)
bilstm       = Bidirectional(LSTM(LSTM_UNITS, return_sequences=True, name='lstm'),
                              name='bilstm')(spatial_drop)
attention    = AttentionLayer(name='attention')(bilstm)
section_input= Input(shape=(SECTION_DIM,), name='section_input')
merged       = Concatenate(name='merge_section')([attention, section_input])
dense        = Dense(DENSE_UNITS, activation='relu', name='dense')(merged)
drop         = Dropout(DROPOUT_RATE, name='dropout')(dense)
outputs      = Dense(NUM_CLASSES, activation='softmax', name='output')(drop)

model = Model(inputs=[text_input, section_input], outputs=outputs)

# Phase 1 compile — GloVe frozen
model.compile(
    optimizer = tf.keras.optimizers.Adam(learning_rate=PHASE1_LR),
    loss      = focal_loss(FOCAL_GAMMA, FOCAL_ALPHA),
    metrics   = ['accuracy']
)
model.summary()

total_p     = sum(np.prod(v.shape) for v in model.variables)
trainable_p = sum(np.prod(v.shape) for v in model.trainable_variables)
print(f"\n      Phase 1 trainable : {trainable_p:,} params (GloVe frozen)")
print(f"      Phase 2 trainable : {total_p:,} params (GloVe unfrozen)")
print(f"      Architecture      : text({MAX_SEQUENCE_LENGTH}) + section({SECTION_DIM})")
print(f"      → GloVe({EMBEDDING_DIM}) → BiLSTM({LSTM_UNITS}×2) → Attention({LSTM_UNITS*2})")
print(f"      → Concat({LSTM_UNITS*2+SECTION_DIM}) → Dense({DENSE_UNITS}) → Softmax({NUM_CLASSES})")


# ── Shared objects (persist across both fit() calls) ───────────────────────────
model_path = MODELS_DIR + 'best_model.keras'

f1_cb = F1Callback(
    val_inputs    = [X_val, sec_val],
    val_labels    = y_val,
    label_encoder = le,
    model_path    = model_path,
    warmup_epochs = WARMUP_EPOCHS,
)


# ══════════════════════════════════════════════════════════════════
# STEP 4a — PHASE 1: GloVe FROZEN (epochs 1 – WARMUP_EPOCHS)
# Trains the classification head with stable GloVe features.
# EarlyStopping applies but with short patience — we want to reach
# WARMUP_EPOCHS before moving to Phase 2.
# ══════════════════════════════════════════════════════════════════
print(f"\n[4/6] Phase 1 training (epochs 1–{WARMUP_EPOCHS}) — GloVe frozen, LR={PHASE1_LR}...")

callbacks_p1 = [
    EarlyStopping(
        monitor              = 'val_loss',
        patience             = PATIENCE_P1,
        restore_best_weights = True,
        verbose              = 1
    ),
    ReduceLROnPlateau(
        monitor  = 'val_loss',
        factor   = 0.5,
        patience = 4,
        min_lr   = 1e-6,
        verbose  = 1
    ),
    f1_cb,
]

history_p1 = model.fit(
    [X_train, sec_train],
    y_train_cat,
    validation_data = ([X_val, sec_val], y_val_cat),
    epochs          = WARMUP_EPOCHS,
    batch_size      = BATCH_SIZE,
    class_weight    = class_weight_dict,
    callbacks       = callbacks_p1,
    verbose         = 1
)

p1_epochs_run = len(history_p1.history['loss'])
print(f"\n      Phase 1 complete — {p1_epochs_run} epochs run")
print(f"      Best val GOV F1 so far : {f1_cb.best_gov_f1:.4f}")
print(f"      Best val Macro F1      : {f1_cb.best_macro_f1:.4f}")


# ══════════════════════════════════════════════════════════════════
# STEP 4b — PHASE 2: GloVe UNFROZEN (epoch WARMUP+1 onwards)
# Recompile OUTSIDE of model.fit() — safe, no train_function crash.
# initial_epoch=p1_epochs_run ensures epoch numbers continue from
# where Phase 1 left off (callbacks see correct absolute epoch).
# ══════════════════════════════════════════════════════════════════
print(f"\n[5/6] Phase 2 training — GloVe unfrozen, LR={PHASE2_LR}...")
print(f"      Unfreezing GloVe embedding layer...")

model.get_layer('glove_embedding').trainable = True

# Recompile BEFORE fit() — this is the correct way in Keras
model.compile(
    optimizer = tf.keras.optimizers.Adam(learning_rate=PHASE2_LR),
    loss      = focal_loss(FOCAL_GAMMA, FOCAL_ALPHA),
    metrics   = ['accuracy']
)

trainable_p2 = sum(np.prod(v.shape) for v in model.trainable_variables)
print(f"      Trainable params now   : {trainable_p2:,} / {total_p:,}")
print(f"      LR reduced to          : {PHASE2_LR}")
print(f"      GloVe now adapting to NOSS domain...")

callbacks_p2 = [
    EarlyStopping(
        monitor              = 'val_loss',
        patience             = PATIENCE_P2,
        restore_best_weights = True,
        verbose              = 1
    ),
    ReduceLROnPlateau(
        monitor  = 'val_loss',
        factor   = 0.5,
        patience = 6,
        min_lr   = 1e-7,
        verbose  = 1
    ),
    f1_cb,   # same F1Callback instance — history accumulates
]

history_p2 = model.fit(
    [X_train, sec_train],
    y_train_cat,
    validation_data = ([X_val, sec_val], y_val_cat),
    initial_epoch   = p1_epochs_run,          # continue epoch numbering from Phase 1
    epochs          = p1_epochs_run + MAX_EPOCHS_P2,
    batch_size      = BATCH_SIZE,
    class_weight    = class_weight_dict,
    callbacks       = callbacks_p2,
    verbose         = 1
)

model.save(model_path)
p2_epochs_run = len(history_p2.history['loss'])
print(f"\n      Phase 2 complete — {p2_epochs_run} epochs run")
print(f"      Model saved (best val_loss) → {model_path}")
print(f"      Model saved (best GOV F1)   → {model_path.replace('.keras', '_best_gov.keras')}")


# ── STEP 6: Training curves ────────────────────────────────────────────────────
print("\n[6/6] Saving training curves...")

# Combine Phase 1 + Phase 2 history for unified plots
def combine(key):
    p1 = history_p1.history.get(key, [])
    p2 = history_p2.history.get(key, [])
    return p1 + p2

acc      = combine('accuracy')
val_acc  = combine('val_accuracy')
loss     = combine('loss')
val_loss = combine('val_loss')
total_epochs_run = len(acc)

fig, axes = plt.subplots(1, 3, figsize=(21, 5))
fig.suptitle(
    f'v6 — BiLSTM + Focal Loss + GloVe Fine-tune  '
    f'(LSTM={LSTM_UNITS}, GOV={GOV_WEIGHT}x, warmup={WARMUP_EPOCHS})',
    fontsize=12
)

# Plot 1 — Accuracy
axes[0].plot(acc,     label='Train', color='steelblue')
axes[0].plot(val_acc, label='Val',   color='orange')
axes[0].axvline(x=p1_epochs_run - 0.5, color='gray', linestyle='--',
                alpha=0.7, label=f'GloVe unfreeze (ep {p1_epochs_run})')
axes[0].set_title('Model Accuracy')
axes[0].set_xlabel('Epoch')
axes[0].set_ylabel('Accuracy')
axes[0].legend()
axes[0].grid(True, alpha=0.3)

# Plot 2 — Loss
axes[1].plot(loss,     label='Train', color='steelblue')
axes[1].plot(val_loss, label='Val',   color='orange')
axes[1].axvline(x=p1_epochs_run - 0.5, color='gray', linestyle='--',
                alpha=0.7, label='GloVe unfreeze')
axes[1].set_title('Focal Loss')
axes[1].set_xlabel('Epoch')
axes[1].set_ylabel('Loss')
axes[1].legend()
axes[1].grid(True, alpha=0.3)

# Plot 3 — F1 Scores (full history across both phases)
axes[2].plot(f1_cb.macro_f1_history, label='Macro F1', color='green')
axes[2].plot(f1_cb.gov_f1_history,   label='GOV F1',   color='red', linestyle='--')
axes[2].axhline(y=0.75, color='red',   linestyle=':', alpha=0.5, label='GOV target (0.75)')
axes[2].axhline(y=0.82, color='green', linestyle=':', alpha=0.5, label='Macro target (0.82)')
axes[2].axvline(x=p1_epochs_run - 0.5, color='gray', linestyle='--',
                alpha=0.7, label='GloVe unfreeze')
axes[2].set_title('Validation F1 Scores')
axes[2].set_xlabel('Epoch')
axes[2].set_ylabel('F1 Score')
axes[2].set_ylim(0, 1)
axes[2].legend()
axes[2].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(OUTPUTS_DIR + 'training_curves.png', dpi=150)
plt.close()

# ── Final summary ──────────────────────────────────────────────────────────────
best_val_acc  = max(val_acc)
best_val_loss = min(val_loss)
train_val_gap = (max(acc) - best_val_acc) * 100

best_gov_ep   = int(np.argmax(f1_cb.gov_f1_history))   + 1
best_macro_ep = int(np.argmax(f1_cb.macro_f1_history)) + 1

print("\n" + "=" * 60)
print("PHASE 5 COMPLETE")
print("=" * 60)
print(f"  Phase 1 epochs         : {p1_epochs_run}  (GloVe frozen)")
print(f"  Phase 2 epochs         : {p2_epochs_run}  (GloVe unfrozen)")
print(f"  Total epochs           : {total_epochs_run}")
print(f"  Best val accuracy      : {best_val_acc:.4f} ({best_val_acc*100:.1f}%)")
print(f"  Best val loss          : {best_val_loss:.4f}")
print(f"  Train/val gap          : {train_val_gap:.1f}%  (target <10%)")
print(f"\n  ── F1 Summary ──────────────────────────────────────────")
print(f"  Best val Macro F1      : {f1_cb.best_macro_f1:.4f}  (epoch {best_macro_ep})")
print(f"  Best val GOV F1        : {f1_cb.best_gov_f1:.4f}  (epoch {best_gov_ep})")
print(f"\n  ── Checkpoints ─────────────────────────────────────────")
print(f"  Best val_loss model    → {model_path}")
print(f"  Best GOV F1 model      → {model_path.replace('.keras', '_best_gov.keras')}")
print(f"  Training curves        → {OUTPUTS_DIR}training_curves.png")
print(f"\n  Next → run 07_evaluate.py")
print(f"  Tip  → evaluate BOTH checkpoints (CHECKPOINT = 'best_loss' / 'best_gov')")
