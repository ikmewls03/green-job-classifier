"""Check trusted local model artifacts without training or launching Streamlit.

The fixed probes verify runtime compatibility, not classification accuracy.
The dashboard additionally applies GOV rules that are not run by this helper.
The default model is the verified TensorFlow 2.15 serialization copy. Select
the original explicitly with --model-name best_model_best_gov.keras when
using the original 2.13 environment. --compare requires byte-identical files;
use migrate_checkpoint.py for a comparison across serialization formats.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import pickle
import sys
import zipfile


PROBES = (
    ("Install solar panels and improve energy efficiency.", "work_activities"),
    ("Ensure compliance with company procedures and regulations.", "performance_criteria"),
    ("Prepare routine administrative records for the department.", "description"),
)
SECTIONS = (
    "descriptor", "work_activities", "performance_criteria", "description", "tasks"
)
DEFAULT_MODEL_NAME = "best_model_best_gov_tf215.keras"
LEGACY_MODEL_NAME = "best_model_best_gov.keras"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def compare_records(current: dict, baseline: dict, tolerance: float) -> float:
    """Require matching artifacts/probes and compare raw probabilities."""
    for key in ("artifact_sha256", "classes", "probes"):
        if current[key] != baseline.get(key):
            raise ValueError(f"Cannot compare: {key} differs from the baseline.")
    old_rows = baseline.get("probabilities", [])
    new_rows = current["probabilities"]
    if len(old_rows) != len(new_rows) or any(
        len(old) != len(new) for old, new in zip(old_rows, new_rows)
    ):
        raise ValueError("Cannot compare: probability matrix shapes differ.")
    differences = []
    for old_row, new_row in zip(old_rows, new_rows):
        for old, new in zip(old_row, new_row):
            old_value, new_value = float(old), float(new)
            if not math.isfinite(old_value) or not math.isfinite(new_value):
                raise ValueError("Cannot compare non-finite probability values.")
            differences.append(abs(old_value - new_value))
    if not differences:
        raise ValueError("Cannot compare empty probability matrices.")
    largest = max(differences)
    if largest > tolerance:
        raise ValueError(
            f"Probe probabilities differ by {largest:.8g}; tolerance is {tolerance:.8g}."
        )
    if current["predicted_labels"] != baseline.get("predicted_labels"):
        raise ValueError("Probe predicted labels differ from the baseline.")
    return largest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--models-dir", type=Path,
        default=Path(__file__).resolve().parents[1] / "models",
    )
    parser.add_argument(
        "--model-name", default=DEFAULT_MODEL_NAME,
        choices=(DEFAULT_MODEL_NAME, LEGACY_MODEL_NAME),
    )
    parser.add_argument("--output", type=Path, help="Write a JSON verification record.")
    parser.add_argument("--compare", type=Path, help="Compare against an earlier record.")
    parser.add_argument("--tolerance", type=float, default=0.0001)
    args = parser.parse_args()
    if not math.isfinite(args.tolerance) or args.tolerance < 0:
        parser.error("--tolerance must be finite and nonnegative")

    artifact_names = (args.model_name, "tokenizer.pkl", "label_encoder.pkl")
    paths = {name: args.models_dir.resolve() / name for name in artifact_names}
    missing = [str(path) for path in paths.values() if not path.is_file()]
    if missing:
        print("Missing inference artifacts:\n" + "\n".join(missing), file=sys.stderr)
        return 1

    # This affects log verbosity only, not the saved model or its weights.
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    import numpy as np
    import tensorflow as tf
    import tensorflow.keras.backend as K
    from tensorflow.keras.preprocessing.sequence import pad_sequences

    class AttentionLayer(tf.keras.layers.Layer):
        def build(self, input_shape):
            self.W = self.add_weight(
                name="att_weight", shape=(input_shape[-1], 1),
                initializer="glorot_uniform", trainable=True,
            )
            self.b = self.add_weight(
                name="att_bias", shape=(input_shape[1], 1),
                initializer="zeros", trainable=True,
            )
            super().build(input_shape)

        def call(self, x):
            scores = K.tanh(K.dot(x, self.W) + self.b)
            return K.sum(x * K.softmax(scores, axis=1), axis=1)

        def compute_output_shape(self, input_shape):
            return input_shape[0], input_shape[-1]

    model = tf.keras.models.load_model(
        str(paths[args.model_name]),
        custom_objects={"AttentionLayer": AttentionLayer}, compile=False,
    )
    with paths["tokenizer.pkl"].open("rb") as stream:
        tokenizer = pickle.load(stream)
    with paths["label_encoder.pkl"].open("rb") as stream:
        encoder = pickle.load(stream)

    classes = [str(label) for label in encoder.classes_]
    if len(classes) != 3 or set(classes) != {"ENV", "GOV", "NONE"}:
        raise ValueError(f"Unexpected label mapping: {classes}")
    input_shapes = [tuple(tensor.shape.as_list()) for tensor in model.inputs]
    if input_shapes != [(None, 100), (None, 5)]:
        raise ValueError(f"Unexpected input shapes: {input_shapes}")

    sequences = tokenizer.texts_to_sequences([text for text, _ in PROBES])
    padded = pad_sequences(sequences, maxlen=100, padding="post", truncating="post")
    section_matrix = np.zeros((len(PROBES), len(SECTIONS)), dtype="float32")
    for index, (_, section) in enumerate(PROBES):
        section_matrix[index, SECTIONS.index(section)] = 1.0
    probabilities = np.asarray(model.predict([padded, section_matrix], verbose=0))
    if probabilities.shape != (len(PROBES), 3):
        raise ValueError(f"Unexpected prediction shape: {probabilities.shape}")
    if not np.isfinite(probabilities).all() or (probabilities < 0).any():
        raise ValueError("Predictions contain invalid probability values.")
    if not np.allclose(probabilities.sum(axis=1), 1.0, atol=0.0001):
        raise ValueError("Prediction rows do not sum to one.")

    saved_metadata = {}
    if zipfile.is_zipfile(paths[args.model_name]):
        with zipfile.ZipFile(paths[args.model_name]) as archive:
            if "metadata.json" in archive.namelist():
                saved_metadata = json.loads(archive.read("metadata.json"))
    versions = {}
    for name in ("tensorflow", "keras", "numpy", "scikit-learn", "streamlit"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = "not installed"

    record = {
        "status": "raw inference probes passed",
        "python": sys.version.split()[0],
        "versions": versions,
        "artifact_sha256": {name: sha256_file(path) for name, path in paths.items()},
        "saved_keras_metadata": saved_metadata,
        "input_shapes": [list(shape) for shape in input_shapes],
        "classes": classes,
        "probes": [{"text": text, "section": section} for text, section in PROBES],
        "probabilities": probabilities.tolist(),
        "predicted_labels": [str(x) for x in encoder.inverse_transform(probabilities.argmax(axis=1))],
        "scope": "Three raw-neural runtime probes; no PDF test, GOV overrides or accuracy measurement.",
    }
    if args.compare:
        baseline = json.loads(args.compare.read_text(encoding="utf-8-sig"))
        record["maximum_probe_difference"] = compare_records(record, baseline, args.tolerance)
        record["baseline_comparison"] = "passed"
    if args.output:
        output = args.output.resolve()
        if output in paths.values() or output == Path(__file__).resolve() or (
            args.compare and output == args.compare.resolve()
        ):
            raise ValueError("Output must not overwrite an artifact, verifier or baseline file.")
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(record, indent=2))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"Verification failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        raise SystemExit(1)
