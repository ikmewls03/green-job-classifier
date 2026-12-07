# Research workflow and execution notes

## Working-directory convention

The app locates `models/` relative to its own file. Most research scripts and `config.py`, however, use paths beginning `fyp_green_classifier/`. With the original code unchanged, run those research commands from the parent directory containing the project folder, and retain that local folder name. A different GitHub repository display name does not automatically update those paths.

`config.py` also creates directories when imported. Running a research script from the repository root can therefore create a misleading nested `fyp_green_classifier/` tree. The inference verifier deliberately does not import `config.py`.

These notes map the historical workflow. They are not a request to rerun training before publication.

The published inference setup uses the separate `best_model_best_gov_tf215.keras` serialization copy. Historical evaluation scripts still name the original archive and were written for the older environment. Installing the optional research packages in the new environment does not automatically update those paths or establish historical-result reproduction.

## Script map

| Scripts | Role and required inputs |
| --- | --- |
| `01_extract_emasco.py` | Initial eMASCO extraction; fixed page-two selection and optional OCR. OCR needs `pytesseract` and the configured external Tesseract executable. |
| `02_extract_noss.py`, `02_extract_noss_new.py` | Original and additional NOSS batches; table-header detection and continuation rows. The new branch recognises English/Malay headers. |
| `03_preprocess.py`, `_new`, `_extra` | Different batches and historical deduplication references. They depend on extracted tables and, in some branches, earlier labelled datasets. |
| `04_keyword_prelabel.py`, `_new`, `_extra` | Annotation suggestions and review spreadsheets. The original lexicon includes SOC; later branches use three classes. |
| `05_merge_labelled_new.py`, `05_merge_extra.py` | Merge reviewed batches into versioned datasets. These scripts are permissive about missing/invalid labels; review is not strictly enforced. |
| `08_augment_gov.py`, `08_augment_env.py` | Historical EDA additions producing v3_aug and v3_aug2. Preserve parent `cu_code` grouping. Comments contain historical targets and commands, not current results. |
| `10_finalize_dataset.py` | Produces canonical v5_final from archived v4_clean and writes a row-drop audit. The preceding one-off contamination transformation is not retained as a complete rebuild step. |
| `00_validate_pipeline.py` | Partial quality gate: duplicate/conflict, artifact and optional truncation checks. It does not implement every check advertised in its docstring. |
| `05_tokenize_embed_v3.py` | Grouped train/validation/test split, train-only tokenizer, GloVe embedding matrix and saved arrays. Overwrites tokenizer/encoder files. |
| `06_train.py` | Two-phase BiLSTM training; writes both checkpoint paths. Runs a single train/validation schedule, not the entire five-fold CV. |
| `07_evaluate.py` | Saved-checkpoint held-out sentence metrics, confusion matrix and attention plots. |
| `08_crossval_weight_search.py` | Three-weight, three-fold reduced-budget search; chooses a weight using macro F1 with a 0.01 tolerance and precision/recall-gap tie-break; then runs five-fold CV with that weight. |
| `09_cu_verdict_eval.py` | Aggregates gold and predicted ENV sentence counts into analysis-unit verdicts. The executed threshold is 0.50 despite stale 70% comments. |
| `13_evaluate_emasco.py` | eMASCO-only sentence and profile analysis within the existing saved test split. It reconstructs source via `cu_code`, so identifier collisions or mixed-source groups must be considered. |
| `11_ingest_new_wave.py`, `11b_rank_candidates.py` | Experimental Wave 2 ingestion and candidate ranking; uses shared cleaning helpers, produces review spreadsheets. |
| `12_merge_wave2.py` | Produces v6_final and rewrites `config.py` to select it. This is an experiment-changing action, not a publication step. |
| `14_crossval_v6_confirm.py` | Five-fold confirmation for Wave 2 at fixed GOV weight 6.0; uses whichever dataset `config.py` currently selects, and only warns if it does not look like v6. |
| `00_reorganize_archive.py` | Moves named historical files into archive; not needed for GitHub upload. |
| `text_cleaning_utils.py` | Cell cleanup and a boundary-preserving `split_on_bullets` helper when called on raw content. The live app uses separate cleaning code. |

## Interpretation of evaluation

Group-disjoint splits address overlap between sentences belonging to the same analysis unit. They do not establish held-out source-document independence, because different CUs from one NOSS document can belong to different folds. The current splitter also does not exclude every augmented row from validation/test merely because it is synthetic; it retains group membership.

The CV functions fit the tokenizer on each fold's training data. Their early stopping and learning-rate scheduling monitor training loss, while the standalone training script monitors validation loss and saves an additional GOV-F1 checkpoint. Therefore the procedures are not identical despite matching architecture and epoch budgets.

Weight search and final CV are conducted on the same overall corpus, rather than inside a fully nested outer evaluation. Label-derived verdict reference values are computed from the gold sentence labels, rather than from a separately annotated occupation-level test set. Keep these boundaries attached to reported results.

The current app applies additional GOV rules; the evaluation scripts reviewed do not apply those rules. Their neural model metrics should not be described as a fresh benchmark of all current extraction and postprocessing behaviour.

## Data versions and reconstruction

The thesis and current configuration retain v5_final, 3,561 rows. The Wave 2 v6_final expansion, 3,816 rows, was rejected in the report. A model-code label of v6 is a separate version axis from the dataset's v6 label.

Several scripts refer to files now under `archive/` using their earlier live paths. Data, GloVe downloads, manual review workbooks and saved split arrays are excluded from the initial GitHub upload. Historical reproduction requires supplying them and reconciling the recorded paths. Do not claim the repository regenerates all thesis results from raw PDFs without additional inputs.

Optional research setup after validating the inference environment:

```powershell
.\.venv-github\Scripts\python.exe -m pip install -r requirements-research.txt
.\.venv-github\Scripts\python.exe -m nltk.downloader punkt punkt_tab
```

WordNet is an optional augmentation fallback; it does not need to be downloaded simply to load the trained model. The OCR executable path is currently hardcoded in the extractor and must be configured for the machine when OCR is used.
