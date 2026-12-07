# Preparation receipt

Prepared 7 December 2026 from the owner's complete code-review ZIP, the supplied directory listing, the final thesis/report and the runtime screenshots.

This receipt records the initial preparation. Subsequent owner-run dependency and checkpoint migration checks have passed; the current status is in `VERIFICATION.md` and `MIGRATION_UPDATE.md`.

## Delivered additions

- `README.md`: project overview, architecture diagram, screenshot, attributed results, supported scope and pending setup status.
- `requirements.txt`: proposed Windows Python 3.10 inference environment using TensorFlow 2.15.1 / Keras 2.15.0 and compatible NumPy 1.x. This is a candidate, not an installation verified against the saved checkpoint.
- `requirements-research.txt`: optional research packages in addition to the inference requirements.
- `.gitattributes`: text/binary handling and line-ending rules.
- `scripts/verify_inference_setup.py`: read-only artifact loading and three raw-neural probes, with optional JSON output and comparison against the original installation.
- `docs/`: research workflow, verification record, step-by-step setup/publication instructions and this receipt.
- `docs/images/dashboard-example.webp`: the owner's supplied dashboard screenshot, copied without image editing.

The ZIP does not replace original application/research files, `.gitignore`, data or model artifacts. Model behaviour and the original `fyp_green` installation have not been changed by these additions. Applying the files and running installation commands are laptop steps still to be performed by the owner.

## Checks performed during preparation

1. All 29 original Python files passed AST syntax parsing.
2. The new verifier compiled successfully without importing TensorFlow.
3. Comparison accepted identical probabilities and differences within tolerance.
4. Comparison rejected different artifact hashes, class order, probability drift, predicted labels, non-finite values and incompatible matrix shapes.
5. The verifier's CLI help ran successfully.
6. Missing artifact paths produced an explicit error and nonzero exit status.
7. Markdown local links/image targets, requirements syntax and archive contents were checked before delivery.

At initial preparation these checks did not establish binary checkpoint compatibility, and the code archive did not contain model files. The owner subsequently verified dependency installation and the serialization bridge with identical learned tensors and close baseline probes. Full updated-dashboard PDF checks and verification from a fresh publication copy are still pending.

## Additional source findings

- `config.py` currently selects v5_final; `12_merge_wave2.py` can rewrite that choice and should not be run as part of publication.
- `09_cu_verdict_eval.py` executes a 0.50 confidence threshold despite stale 70% explanatory comments.
- The verdict evaluator derives reference verdicts from gold sentence ENV counts.
- The CV scripts fit vocabulary independently per training fold but use training-loss callbacks, unlike the standalone validation-loss training script.
- The live app's GOV rules are not part of the reviewed offline metric calculations.
- Source group separation and fully independent hyperparameter evaluation are different claims; the notes preserve that distinction.

## Primary command/API references

- Keras legacy compatibility matrix: https://keras.io/getting_started/#tensorflow-compatibility
- Python virtual environments: https://docs.python.org/3.10/library/venv.html
- Streamlit module launch: https://docs.streamlit.io/develop/concepts/architecture/run-your-app
- pip dependency checking: https://pip.pypa.io/en/stable/cli/pip_check/

No remote GitHub repository has been created or pushed by this preparation.
