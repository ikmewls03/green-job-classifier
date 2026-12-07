# Checkpoint migration update

The original archive loaded under TensorFlow 2.13, while direct loading under 2.15 failed at the embedding weight restoration step. The owner completed the architecture/NumPy-tensor bridge using `migrate_checkpoint.py`.

The supplied output confirms:

- TensorFlow 2.15.1 / Keras 2.15.0 loaded and reloaded the separate converted checkpoint.
- Every learned tensor matched the exported original values, shapes and dtypes.
- The three raw prediction labels matched the original baseline.
- The largest probe probability difference was 1.7881393432617188e-7, within the 0.0001 tolerance.
- The converted model is `models/best_model_best_gov_tf215.keras`; original artifacts were preserved.

The updated setup verifier selects this converted filename by default. Its optional strict file-hash comparison is not the cross-format migration test; the migration record is the authority for the conversion check.

After extracting this update into the project root, run `scripts/use_converted_checkpoint.py` with `.venv-github`'s Python. It checks the actual converted file against the existing local report before updating the app's filename references and Git include rule. It also places the exact report in `docs/model_compatibility.json`.

Subsequent screenshots show extraction, prediction and aggregation for a NOSS Audit Tenaga document and an eMASCO Agricultural Manager profile. A staged-copy check and broader cross-machine installation remain separate checks. No new accuracy results are established by these runtime checks. See `GITHUB_NEXT_STEPS.md` for the remaining commands.

The switch helper was checked for its successful source edit, original-artifact preservation, repeat execution and rejection of a changed checkpoint file. The setup verifier passed syntax/CLI/missing-artifact checks. The actual migration ran on the owner's laptop; the preparation environment still does not contain the binary model.
