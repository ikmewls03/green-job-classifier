# Verification record

Date prepared: 7 December 2026.

## Confirmed

- The owner supplied an archive containing 29 Python files: one application and 28 research/configuration scripts.
- All 29 original files passed static syntax parsing. They were not all executed.
- The recovered environment is Windows Python 3.10.20, TensorFlow 2.13.0 and Keras 2.13.1.
- The owner's screenshot shows the original app analysing the eMASCO Sustainability Manager profile (1214-13), with six extracted sentences: three ENV, two GOV and one NONE, and a GREEN verdict. This demonstrates that this example reached prediction and aggregation; it is not a correctness score.
- `pip check` in that original environment reports that TensorFlow Intel 2.13 requires `typing-extensions<4.6.0,>=3.6.6`, while version 4.15.0 is installed. The screenshot may not show every diagnostic.
- The uploaded `config.py` selects `sentences_labelled_v5_final.csv`.
- The separate `.venv-github` installation reports no broken requirements, with TensorFlow 2.15.1 and Keras 2.15.0.
- Direct loading of the original `.keras` archive failed across the 2.13/2.15 boundary. `migrate_checkpoint.py` exported architecture JSON and NumPy tensors from the original environment and saved a separate 2.15 checkpoint.
- The owner's verification screenshot reports identical learned tensors and matching probe labels. Both reconstructed and reloaded-copy maximum probability differences were 1.7881393432617188e-7, below the 0.0001 comparison tolerance.
- This establishes serialization/inference compatibility for the checked tensors/probes, not a new model accuracy measurement or full-PDF validation.
- Subsequent dashboard screenshots show the NOSS `LE-030-4_2012.pdf` (Audit Tenaga) processed into four CUs and 18 sentences: seven ENV, five GOV and six NONE, with two CUs flagged GREEN and two NON-GREEN.
- The eMASCO Agricultural Manager profile (1311-02) produced three description sentences and nine task sentences: two ENV, three GOV and seven NONE, with a GREEN profile verdict.
- These document runs demonstrate extraction, classification and aggregation. The supplied screenshots do not independently validate their labels or prove CSV downloads and every attention view were exercised.
- The staged-file summary includes the application, original and converted checkpoints, matching encoders, dependency files, helper scripts and `docs/model_compatibility.json`. It does not list the environment, raw data or ignored conversion working files.

## Remaining checks and known limits

1. Exercise CSV downloads and optional attention controls if they are to be marked verified; successful screenshots alone do not establish those interactions.
2. Export the staged files into a fresh folder and run the converted-model setup verifier there. This checks the tracked-file artifact set without the ignored local datasets.
3. Capture the installed Windows/Python 3.10 package versions in `requirements-lock-win-py310.txt`. The isolated environment installation already passed; the lock records its resolved transitive versions.
4. Confirm which dataset and run produced the retained checkpoint, tokenizer and encoder. Record their SHA-256 hashes from the verifier. Filenames and `config.py` alone are insufficient provenance.
5. Reconcile the sidebar's 3,816-sentence count with the retained 3,561-row dataset once checkpoint provenance is established. The preparation files do not change the original application.
6. A fresh clone on another machine has not been tested. Do not generalise the Windows setup checks to Linux/macOS or claim new evaluation results.
7. Preserve the historical research limitations rather than treating the successful inference packaging as a raw-data-to-thesis-results rebuild.

## Verify the published runtime model

From the project root, after copying the preparation files:

```powershell
.\.venv-github\Scripts\python.exe scripts/verify_inference_setup.py --output outputs/inference-runtime.json
```

`outputs/` is excluded by the current `.gitignore`. The verifier defaults to `best_model_best_gov_tf215.keras`. It does not train, modify model files or import the configuration module. It loads the trusted local artifacts and runs three fixed raw-neural inference probes. Its optional `--compare` mode is for byte-identical artifact sets; do not use it to compare the original and converted archive hashes. Cross-format comparison was performed by the migration helper, including identical learned tensors. Real-PDF app checks are also required.

For a new migration only, preserve the original baseline, run `migrate_checkpoint.py export` using the original TensorFlow 2.13 environment, then `migrate_checkpoint.py verify` using the 2.15 environment. Those commands refuse to overwrite an existing export/converted copy. The conversion already passed on the owner's laptop, so there is no need to repeat it.

If the candidate differs or fails to load, preserve the original setup and inspect the failure. Do not replace the original artifacts or rerun training to make this packaging check pass.

## What was not verified remotely

The preparation environment did not contain the owner's saved classifier or encoders. Windows dependency resolution, binary loading, migration and both PDF-flow checks were run on the owner's laptop and evidenced by the supplied screenshots. The thesis metrics remain attributed historical results, not newly reproduced benchmarks. The next staged-copy check is an additional packaging check, not another model evaluation.
