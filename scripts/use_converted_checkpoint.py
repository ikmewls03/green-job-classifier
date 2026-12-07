"""Select the verified TF 2.15 copy without replacing the original checkpoint."""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
from pathlib import Path


OLD_NAME = "best_model_best_gov.keras"
NEW_NAME = "best_model_best_gov_tf215.keras"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    root = parser.parse_args().root.resolve()
    report_path = root / "outputs/model_migration/compatibility_verification.json"
    report_bytes = report_path.read_bytes()
    report = json.loads(report_bytes.decode("utf-8-sig"))
    if report.get("learned_tensors_identical") is not True or report.get("baseline_comparison") != "passed":
        raise ValueError("The migration record does not confirm identical tensors and passed probes.")
    if report.get("converted_model") != NEW_NAME:
        raise ValueError("The migration record names an unexpected model.")
    checkpoint = root / "models" / NEW_NAME
    actual_hash = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    if actual_hash != report.get("converted_model_sha256"):
        raise ValueError("Converted checkpoint does not match the verified file hash.")

    app = root / "app/streamlit_app.py"
    before = app.read_bytes()
    text = before.decode("utf-8-sig")
    count = text.count(OLD_NAME)
    if count == 2:
        updated = text.replace(OLD_NAME, NEW_NAME)
    elif count == 0 and text.count(NEW_NAME) == 2:
        updated = text
    else:
        raise ValueError("App filename references differ from the reviewed source. No app change made.")
    ast.parse(updated, filename=str(app))

    destination = root / "docs/model_compatibility.json"
    if destination.exists() and destination.read_bytes() != report_bytes:
        raise FileExistsError("A different docs/model_compatibility.json already exists. Review it first.")
    ignore_path = root / ".gitignore"
    ignore_bytes = ignore_path.read_bytes()
    ignore_text = ignore_bytes.decode("utf-8-sig")
    additions = [line for line in (".venv-github/", f"!/models/{NEW_NAME}") if line not in ignore_text.splitlines()]
    if additions:
        ignore_text = ignore_text.rstrip("\r\n") + "\n\n# Verified TensorFlow 2.15 inference copy\n" + "\n".join(additions) + "\n"

    if updated != text:
        backup = root / "outputs/model_migration" / (
            "streamlit_app_before_switch_" + hashlib.sha256(before).hexdigest()[:12] + ".py"
        )
        if backup.exists() and backup.read_bytes() != before:
            raise FileExistsError("The app backup path contains different bytes.")
        backup.write_bytes(before)
        prefix = b"\xef\xbb\xbf" if before.startswith(b"\xef\xbb\xbf") else b""
        app.write_bytes(prefix + updated.encode("utf-8"))
    if additions:
        prefix = b"\xef\xbb\xbf" if ignore_bytes.startswith(b"\xef\xbb\xbf") else b""
        ignore_path.write_bytes(prefix + ignore_text.encode("utf-8"))
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(report_bytes)
    print("SWITCH PASSED: converted checkpoint hash matches the verification record.")
    print(f"Application now selects models/{NEW_NAME}.")
    print("Original model and encoders remain unchanged. Backup app is under outputs/model_migration/.")
    print("Git ignore rules include the converted checkpoint; provenance is in docs/model_compatibility.json.")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        raise SystemExit(f"Switch stopped: {type(exc).__name__}: {exc}")
