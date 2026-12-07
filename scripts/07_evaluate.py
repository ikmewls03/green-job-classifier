import numpy as np
import pickle
import os
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.layers import Layer
from sklearn.metrics import (classification_report, confusion_matrix,
                             accuracy_score, f1_score)
import tensorflow.keras.backend as K

# ── Paths ──────────────────────────────────────────────────────────────────────
SPLITS_DIR  = 'fyp_green_classifier/data/splits/'
MODELS_DIR  = 'fyp_green_classifier/models/'
OUTPUTS_DIR = 'fyp_green_classifier/outputs/'
os.makedirs(OUTPUTS_DIR, exist_ok=True)

# ── Which model checkpoint to evaluate ────────────────────────────────────────
# Switch between 'best_loss' and 'best_gov' to compare both checkpoints.
# 'best_loss'  → best_model.keras           (lowest val_loss)
# 'best_gov'   → best_model_best_gov.keras  (highest val GOV F1)
CHECKPOINT = 'best_gov'  # change to 'best_gov' to test other checkpoint

MODEL_PATHS = {
    'best_loss': MODELS_DIR + 'best_model.keras',
    'best_gov' : MODELS_DIR + 'best_model_best_gov.keras',
}
MODEL_FILE = MODEL_PATHS[CHECKPOINT]


# ── Custom layer — must redefine to load model ─────────────────────────────────
class AttentionLayer(Layer):
    """
    Bahdanau-style additive attention.
    Must be redefined here so Keras can reconstruct the model architecture.
    """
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


# ── STEP 1: Load ───────────────────────────────────────────────────────────────
print("=" * 60)
print("PHASE 6 — MODEL EVALUATION (v5 — dual checkpoint support)")
print("=" * 60)
print(f"\n  Evaluating checkpoint : {CHECKPOINT.upper()}")
print(f"  Model file            : {MODEL_FILE}")

print("\n[1/5] Loading model, data and encoders...")

# ══════════════════════════════════════════════════════════════════
# FIX — compile=False
# The model was trained with a custom Focal Loss function.
# Keras cannot deserialize the custom loss by name during load_model.
# compile=False tells Keras to skip restoring the compile config
# (optimizer + loss) and only restore the model architecture + weights.
# This is safe for evaluation since we only call model.predict(),
# which does not require a compiled loss function.
# ══════════════════════════════════════════════════════════════════
model = load_model(
    MODEL_FILE,
    custom_objects = {'AttentionLayer': AttentionLayer},
    compile        = False    # ← focal loss is custom; skip compile config at load
)

X_test   = np.load(SPLITS_DIR + 'X_test.npy')
sec_test = np.load(SPLITS_DIR + 'sec_test.npy')
y_test   = np.load(SPLITS_DIR + 'y_test.npy')

with open(MODELS_DIR + 'label_encoder.pkl', 'rb') as f:
    le = pickle.load(f)
with open(MODELS_DIR + 'tokenizer.pkl', 'rb') as f:
    tokenizer = pickle.load(f)

class_names = list(le.classes_)
print(f"      Checkpoint    : {CHECKPOINT}")
print(f"      Test set size : {len(X_test)} sentences")
print(f"      Classes       : {class_names}")
print(f"      Section input : {sec_test.shape}")

# Print test class distribution
unique, counts = np.unique(y_test, return_counts=True)
print(f"\n      Test class distribution:")
for u, c in zip(unique, counts):
    print(f"        {le.classes_[u]} ({u}): {c} samples ({c/len(y_test)*100:.1f}%)")


# ── STEP 2: Predictions ────────────────────────────────────────────────────────
print("\n[2/5] Running predictions on test set...")
y_pred_probs = model.predict([X_test, sec_test], verbose=0)
y_pred       = np.argmax(y_pred_probs, axis=1)
y_true       = y_test

overall_acc = accuracy_score(y_true, y_pred)
print(f"      Overall accuracy : {overall_acc:.4f} ({overall_acc*100:.1f}%)")


# ── STEP 3: Classification report ──────────────────────────────────────────────
print("\n[3/5] Per-class metrics...")
report = classification_report(y_true, y_pred, target_names=class_names, digits=4)
print(report)

# Compute key metrics
macro_f1    = f1_score(y_true, y_pred, average='macro',    zero_division=0)
weighted_f1 = f1_score(y_true, y_pred, average='weighted', zero_division=0)
per_class   = f1_score(y_true, y_pred, average=None,       zero_division=0)

gov_idx  = class_names.index('GOV')
env_idx  = class_names.index('ENV')
none_idx = class_names.index('NONE')

gov_f1  = per_class[gov_idx]
env_f1  = per_class[env_idx]
none_f1 = per_class[none_idx]

# Target check
print(f"  ── Target Check ───────────────────────────────────────")
print(f"  Accuracy  > 85%  : {overall_acc*100:.1f}%     {'✓ HIT' if overall_acc > 0.85 else '✗ MISS'}")
print(f"  Macro F1  > 0.82 : {macro_f1:.4f}   {'✓ HIT' if macro_f1 > 0.82 else '✗ MISS'}")
print(f"  GOV F1    > 0.75 : {gov_f1:.4f}   {'✓ HIT' if gov_f1 > 0.75 else '✗ MISS'}")
print(f"  ───────────────────────────────────────────────────────")
print(f"  ENV F1           : {env_f1:.4f}")
print(f"  NONE F1          : {none_f1:.4f}")
print(f"  Weighted F1      : {weighted_f1:.4f}")

# Save full report to file
report_path = OUTPUTS_DIR + 'evaluation_report.txt'
with open(report_path, 'w', encoding='utf-8') as f:
    f.write("PHASE 6 — EVALUATION REPORT (v5 — BiLSTM + Focal Loss + Section)\n")
    f.write("=" * 60 + "\n\n")
    f.write(f"Checkpoint       : {CHECKPOINT}\n")
    f.write(f"Model file       : {MODEL_FILE}\n")
    f.write(f"Test set size    : {len(X_test)} sentences\n")
    f.write(f"Overall accuracy : {overall_acc:.4f} ({overall_acc*100:.1f}%)\n\n")
    f.write("Per-class metrics:\n")
    f.write(report)
    f.write("\n── Target Check ────────────────────────────────────────\n")
    f.write(f"Accuracy  > 85%  : {overall_acc*100:.1f}%    {'HIT' if overall_acc > 0.85 else 'MISS'}\n")
    f.write(f"Macro F1  > 0.82 : {macro_f1:.4f}  {'HIT' if macro_f1 > 0.82 else 'MISS'}\n")
    f.write(f"GOV F1    > 0.75 : {gov_f1:.4f}  {'HIT' if gov_f1 > 0.75 else 'MISS'}\n")
    f.write(f"Weighted F1      : {weighted_f1:.4f}\n")
print(f"\n      Report saved → {report_path}")


# ── STEP 4: Confusion matrix ───────────────────────────────────────────────────
print("\n[4/5] Plotting confusion matrix...")
cm = confusion_matrix(y_true, y_pred)

fig, ax = plt.subplots(figsize=(8, 6))
sns.heatmap(
    cm, annot=True, fmt='d', cmap='Greens',
    xticklabels=class_names, yticklabels=class_names,
    linewidths=0.5, ax=ax
)
ax.set_title(
    f'Confusion Matrix — BiLSTM + Focal Loss + Section ({CHECKPOINT})\n'
    f'Accuracy={overall_acc*100:.1f}%  |  Macro F1={macro_f1:.3f}  |  GOV F1={gov_f1:.3f}',
    fontsize=12
)
ax.set_ylabel('True Label',      fontsize=12)
ax.set_xlabel('Predicted Label', fontsize=12)
plt.tight_layout()
cm_path = OUTPUTS_DIR + 'confusion_matrix.png'
plt.savefig(cm_path, dpi=150)
plt.close()
print(f"      Saved: {cm_path}")


# ── STEP 5: Attention heatmaps ─────────────────────────────────────────────────
print("\n[5/5] Generating attention heatmaps...")

bilstm_output_model = tf.keras.Model(
    inputs  = model.input,
    outputs = model.get_layer('bilstm').output
)

index_to_word = {v: k for k, v in tokenizer.word_index.items()}

SECTIONS = ['descriptor', 'work_activities', 'performance_criteria',
            'description', 'tasks']

def get_attention_weights(x_input, sec_input):
    bilstm_out = bilstm_output_model.predict(
        [x_input[np.newaxis, :], sec_input[np.newaxis, :]], verbose=0
    )
    attn_layer = model.get_layer('attention')
    W = attn_layer.get_weights()[0]
    b = attn_layer.get_weights()[1]
    scores  = np.tanh(np.dot(bilstm_out[0], W) + b)
    weights = np.exp(scores) / np.sum(np.exp(scores))
    return weights.flatten()

def tokens_to_words(token_seq):
    return [index_to_word.get(t, '') for t in token_seq if t != 0]

# Pick one correctly classified sample per class
samples = []
for class_idx in range(NUM_CLASSES := 3):
    correct_idxs = np.where((y_true == class_idx) & (y_pred == class_idx))[0]
    if len(correct_idxs) > 0:
        samples.append(correct_idxs[0])

fig, axes = plt.subplots(len(samples), 1, figsize=(16, 4 * len(samples)))
if len(samples) == 1:
    axes = [axes]

for plot_idx, sample_idx in enumerate(samples):
    x_input    = X_test[sample_idx]
    s_input    = sec_test[sample_idx]
    true_label = class_names[y_true[sample_idx]]
    pred_label = class_names[y_pred[sample_idx]]
    confidence = y_pred_probs[sample_idx][y_pred[sample_idx]]

    words   = tokens_to_words(x_input)
    weights = get_attention_weights(x_input, s_input)[:len(words)]
    if weights.max() > 0:
        weights = weights / weights.max()

    sec_idx  = int(np.argmax(s_input)) if s_input.sum() > 0 else -1
    sec_name = SECTIONS[sec_idx] if sec_idx >= 0 else 'unknown'

    ax     = axes[plot_idx]
    colors = plt.cm.YlOrRd(weights)
    ax.bar(range(len(words)), weights, color=colors, edgecolor='grey', linewidth=0.3)
    ax.set_xticks(range(len(words)))
    ax.set_xticklabels(words, rotation=45, ha='right', fontsize=8)
    ax.set_title(
        f"True: {true_label}  |  Pred: {pred_label}  |  "
        f"Conf: {confidence:.2%}  |  Section: {sec_name}",
        fontsize=11
    )
    ax.set_ylabel('Attention Weight')
    ax.set_ylim(0, 1.1)

plt.suptitle(
    f'Attention Heatmaps — v5 BiLSTM + Focal Loss  [{CHECKPOINT} checkpoint]',
    fontsize=13, y=1.01
)
plt.tight_layout()
heatmap_path = OUTPUTS_DIR + 'attention_heatmaps.png'
plt.savefig(heatmap_path, dpi=150, bbox_inches='tight')
plt.close()
print(f"      Saved: {heatmap_path}")


# ── Final summary ──────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("PHASE 6 COMPLETE")
print("=" * 60)
print(f"\n  Checkpoint evaluated  : {CHECKPOINT}")
print(f"\n  ── Final Test Metrics ──────────────────────────────────")
print(f"  Accuracy             : {overall_acc*100:.1f}%")
print(f"  Macro F1             : {macro_f1:.4f}")
print(f"  Weighted F1          : {weighted_f1:.4f}")
print(f"  ENV F1               : {env_f1:.4f}  (support={np.sum(y_true==env_idx)})")
print(f"  GOV F1               : {gov_f1:.4f}  (support={np.sum(y_true==gov_idx)})")
print(f"  NONE F1              : {none_f1:.4f}  (support={np.sum(y_true==none_idx)})")
print(f"\n  ── Target Check ────────────────────────────────────────")
print(f"  Accuracy  > 85%  : {overall_acc*100:.1f}%    {'✓ HIT' if overall_acc > 0.85 else '✗ MISS'}")
print(f"  Macro F1  > 0.82 : {macro_f1:.4f}   {'✓ HIT' if macro_f1 > 0.82 else '✗ MISS'}")
print(f"  GOV F1    > 0.75 : {gov_f1:.4f}   {'✓ HIT' if gov_f1 > 0.75 else '✗ MISS'}")
print(f"\n  ── Outputs ─────────────────────────────────────────────")
print(f"  evaluation_report.txt  → {report_path}")
print(f"  confusion_matrix.png   → {cm_path}")
print(f"  attention_heatmaps.png → {heatmap_path}")
print(f"\n  ── Tip: Test the other checkpoint ──────────────────────")
print(f"  Change CHECKPOINT = 'best_gov' at the top of this script")
print(f"  and re-run to compare GOV F1 from the best_gov checkpoint.")
