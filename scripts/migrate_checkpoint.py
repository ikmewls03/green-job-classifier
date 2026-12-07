"""Bridge an existing TF/Keras 2.13 checkpoint to Keras 2.15 without training.

Run export with the original Python, then verify with .venv-github's Python.
Original model and encoder files are never overwritten. Architecture JSON and
NumPy tensors bridge the version boundary. Verification requires identical
learned tensors and close probes before saving/reloading a new .keras copy.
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
import tempfile


ROOT = Path(__file__).resolve().parents[1]
ORIGINAL_NAME = "best_model_best_gov.keras"
CONVERTED_NAME = "best_model_best_gov_tf215.keras"
ENCODER_NAMES = ("tokenizer.pkl", "label_encoder.pkl")
SECTIONS = ("descriptor", "work_activities", "performance_criteria", "description", "tasks")


def file_hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def tensor_hash(model, np):
    """Hash every layer's learned tensors, including shapes and dtypes."""
    digest = hashlib.sha256()
    for layer in sorted(model.layers, key=lambda item: item.name):
        weights = layer.get_weights()
        if not weights:
            continue
        digest.update(json.dumps([layer.name, len(weights)]).encode())
        for weight in weights:
            array = np.ascontiguousarray(weight)
            digest.update(json.dumps([list(array.shape), array.dtype.str]).encode())
            digest.update(array.tobytes(order="C"))
    return digest.hexdigest()


def compare_probes(actual, expected, tolerance):
    if actual["classes"] != expected.get("classes"):
        raise ValueError("Class order changed.")
    if actual["probes"] != expected.get("probes"):
        raise ValueError("Probe inputs changed.")
    new_rows, old_rows = actual["probabilities"], expected.get("probabilities", [])
    if not old_rows or len(new_rows) != len(old_rows) or any(
        len(new) != len(old) for new, old in zip(new_rows, old_rows)
    ):
        raise ValueError("Probability matrix dimensions do not match.")
    differences = []
    for new_row, old_row in zip(new_rows, old_rows):
        for new, old in zip(new_row, old_row):
            if not math.isfinite(float(new)) or not math.isfinite(float(old)):
                raise ValueError("Non-finite probe probability.")
            differences.append(abs(float(new) - float(old)))
    largest = max(differences)
    if largest > tolerance:
        raise ValueError(f"Probe drift {largest:.8g} exceeds tolerance {tolerance:.8g}.")
    if actual["predicted_labels"] != expected.get("predicted_labels"):
        raise ValueError("Probe labels changed.")
    return largest


def runtime():
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    import numpy as np
    import tensorflow as tf
    import tensorflow.keras.backend as K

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

    return tf, np, {"AttentionLayer": AttentionLayer}


def probe(model, tokenizer, encoder, baseline, tf, np):
    from tensorflow.keras.preprocessing.sequence import pad_sequences

    classes = [str(value) for value in encoder.classes_]
    if len(classes) != 3 or set(classes) != {"ENV", "GOV", "NONE"}:
        raise ValueError(f"Unexpected class mapping: {classes}")
    shapes = [tuple(tensor.shape.as_list()) for tensor in model.inputs]
    if shapes != [(None, 100), (None, 5)]:
        raise ValueError(f"Unexpected model input shapes: {shapes}")
    probes = baseline["probes"]
    if not probes:
        raise ValueError("The baseline has no probes.")
    text = [item["text"] for item in probes]
    padded = pad_sequences(
        tokenizer.texts_to_sequences(text), maxlen=100,
        padding="post", truncating="post",
    )
    sections = np.zeros((len(probes), 5), dtype="float32")
    for index, item in enumerate(probes):
        sections[index, SECTIONS.index(item["section"])] = 1.0
    probabilities = np.asarray(model.predict([padded, sections], verbose=0))
    if probabilities.shape != (len(probes), 3) or not np.isfinite(probabilities).all():
        raise ValueError("Invalid prediction matrix.")
    if (probabilities < 0).any() or not np.allclose(probabilities.sum(axis=1), 1, atol=0.0001):
        raise ValueError("Invalid probability values.")
    return {
        "classes": classes,
        "probes": probes,
        "probabilities": probabilities.tolist(),
        "predicted_labels": [str(x) for x in encoder.inverse_transform(probabilities.argmax(axis=1))],
    }


def save_copy(model, destination, tf, custom_objects, check):
    """Validate a temporary saved model before publishing a new filename."""
    if destination.exists():
        raise FileExistsError(f"Refusing to overwrite existing file: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(
        prefix="checkpoint_copy_", suffix=destination.suffix, dir=destination.parent,
    )
    os.close(handle)
    temporary = Path(temporary)
    try:
        model.save(str(temporary))
        reloaded = tf.keras.models.load_model(
            str(temporary), custom_objects=custom_objects, compile=False,
        )
        check(reloaded)
        if destination.exists():
            raise FileExistsError(f"Destination appeared while saving: {destination}")
        os.replace(temporary, destination)
    finally:
        if temporary.exists():
            temporary.unlink()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("export", "verify"))
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--tolerance", type=float, default=0.0001)
    args = parser.parse_args()
    if not math.isfinite(args.tolerance) or args.tolerance < 0:
        parser.error("Tolerance must be finite and nonnegative.")
    root = args.root.resolve()
    models = root / "models"
    work = root / "outputs" / "model_migration"
    baseline_path = root / "outputs" / "inference-baseline.json"
    baseline = json.loads(baseline_path.read_text(encoding="utf-8-sig"))
    source_paths = {name: models / name for name in (ORIGINAL_NAME, *ENCODER_NAMES)}
    original_hashes = {name: file_hash(path) for name, path in source_paths.items()}
    if original_hashes != baseline.get("artifact_sha256"):
        raise ValueError("Original artifacts no longer match the saved baseline. No conversion performed.")

    # Load only the owner's existing trusted encoders.
    with source_paths["tokenizer.pkl"].open("rb") as stream:
        tokenizer = pickle.load(stream)
    with source_paths["label_encoder.pkl"].open("rb") as stream:
        encoder = pickle.load(stream)
    tf, np, custom_objects = runtime()
    expected_version = "2.13." if args.stage == "export" else "2.15."
    if not tf.__version__.startswith(expected_version):
        raise ValueError(
            f"Stage {args.stage} requires TensorFlow {expected_version}x; got {tf.__version__}. "
            "Use the original Python for export and .venv-github for verify."
        )

    architecture_path = work / "architecture_tf213.json"
    weights_path = work / "weights_tf213.npz"
    manifest_path = work / "export_manifest.json"
    target = models / CONVERTED_NAME
    result_path = work / "compatibility_verification.json"

    if args.stage == "export":
        if architecture_path.exists() or weights_path.exists() or manifest_path.exists():
            raise FileExistsError("An export already exists in outputs/model_migration. Use verify next; no files overwritten.")
        model = tf.keras.models.load_model(
            str(source_paths[ORIGINAL_NAME]), custom_objects=custom_objects, compile=False,
        )
        learned_hash = tensor_hash(model, np)
        original_probe = probe(model, tokenizer, encoder, baseline, tf, np)
        compare_probes(original_probe, baseline, args.tolerance)

        work.mkdir(parents=True, exist_ok=True)
        architecture_path.write_text(model.to_json(), encoding="utf-8")
        arrays = {}
        layers = {}
        for layer in sorted(model.layers, key=lambda item: item.name):
            keys = []
            for weight in layer.get_weights():
                key = f"weight_{len(arrays):05d}"
                arrays[key] = np.asarray(weight)
                keys.append(key)
            if keys:
                layers[layer.name] = keys
        np.savez_compressed(str(weights_path), **arrays)
        if {name: file_hash(path) for name, path in source_paths.items()} != original_hashes:
            raise ValueError("Original artifacts changed during export; investigate before continuing.")
        manifest = {
            "status": "Architecture and learned tensors exported from original environment",
            "source_artifact_sha256": original_hashes,
            "architecture_sha256": file_hash(architecture_path),
            "weights_file_sha256": file_hash(weights_path),
            "learned_tensors_sha256": learned_hash,
            "layer_weight_keys": layers,
            "export_tensorflow": tf.__version__,
        }
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        print("EXPORT PASSED: original artifacts unchanged; architecture and learned tensors exported.")
        print(f"Export folder: {work}")
        print("Next run the verify stage using .venv-github's Python.")
    else:
        if target.exists() or result_path.exists():
            raise FileExistsError("A converted model or verification record already exists. No files overwritten.")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest["source_artifact_sha256"] != original_hashes:
            raise ValueError("Export manifest does not match the original artifacts.")
        if file_hash(architecture_path) != manifest["architecture_sha256"] or (
            file_hash(weights_path) != manifest["weights_file_sha256"]
        ):
            raise ValueError("Exported architecture or tensor file changed since export.")
        model = tf.keras.models.model_from_json(
            architecture_path.read_text(encoding="utf-8"), custom_objects=custom_objects,
        )
        actual_layer_names = {layer.name for layer in model.layers if layer.get_weights()}
        if actual_layer_names != set(manifest["layer_weight_keys"]):
            raise ValueError("Reconstructed model's weighted layer names do not match the export.")
        with np.load(str(weights_path), allow_pickle=False) as arrays:
            expected_keys = {
                key for keys in manifest["layer_weight_keys"].values() for key in keys
            }
            if set(arrays.files) != expected_keys:
                raise ValueError("Exported weight arrays do not match the manifest.")
            for name, keys in manifest["layer_weight_keys"].items():
                model.get_layer(name).set_weights([arrays[key] for key in keys])
        if tensor_hash(model, np) != manifest["learned_tensors_sha256"]:
            raise ValueError("Reconstructed model has different learned tensors.")
        largest = compare_probes(probe(model, tokenizer, encoder, baseline, tf, np), baseline, args.tolerance)
        reloaded_probe = {}

        def check_native(reloaded):
            if tensor_hash(reloaded, np) != manifest["learned_tensors_sha256"]:
                raise ValueError("New native archive changed learned tensors.")
            record = probe(reloaded, tokenizer, encoder, baseline, tf, np)
            difference = compare_probes(record, baseline, args.tolerance)
            reloaded_probe.update(record)
            reloaded_probe["maximum_probe_difference"] = difference

        save_copy(model, target, tf, custom_objects, check_native)
        unchanged = {name: file_hash(path) for name, path in source_paths.items()}
        if unchanged != original_hashes:
            raise ValueError("Original artifacts changed during verification; investigate before publication.")
        record = {
            "status": "compatibility verification passed",
            "tensorflow": tf.__version__,
            "keras": importlib.metadata.version("keras"),
            "source_artifact_sha256": original_hashes,
            "converted_model": CONVERTED_NAME,
            "converted_model_sha256": file_hash(target),
            "learned_tensors_sha256": manifest["learned_tensors_sha256"],
            "learned_tensors_identical": True,
            "reconstructed_probe_maximum_difference": largest,
            "baseline_comparison": "passed",
            **reloaded_probe,
            "scope": "All learned tensors checked; three raw inference probes compared. No PDF or accuracy evaluation.",
        }
        result_path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(record, indent=2))
        print(f"COMPATIBILITY PASSED. Separate converted model: {target}")
        print("The application still uses the original model filename. Switch its path only after reviewing this result.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"Migration stopped: {type(exc).__name__}: {exc}", file=sys.stderr)
        raise SystemExit(1)
