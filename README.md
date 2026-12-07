# Green Job Classifier

An NLP research prototype for screening Malaysian occupational text for environmental and governance evidence. It processes NOSS Competency Units and eMASCO job profiles, classifies sentences with a section-aware BiLSTM and attention model, and presents the evidence behind GREEN/NOT-GREEN verdicts in Streamlit.

**Author:** Ikmal Bin Abdul Rahim  
**Final Year Project:** Universiti Putra Malaysia, 2026  
**Supervisor:** Prof. Dr. Mohd. Fadlee bin A. Rasid

> Local runtime checks: the isolated Windows Python 3.10 environment passes `pip check`, the converted checkpoint preserves all learned tensors, and three raw prediction probes agree within 1.79e-7. NOSS and eMASCO uploads have produced extraction, prediction and verdict outputs in the updated dashboard. These are runtime checks, not a repeat of the research evaluation. See [verification details](docs/VERIFICATION.md).

![eMASCO Agricultural Manager example with sentence evidence and a GREEN verdict](docs/images/emasco-agricultural-manager.webp)

![NOSS Audit Tenaga example with two of four CUs flagged GREEN](docs/images/noss-audit-tenaga.webp)

The examples show observed application outputs without independent document-level ground truth. The app also retains a historical sidebar count of 3,816 sentences; the final report and current configuration retain the 3,561-row v5 dataset. Static display text does not establish checkpoint provenance.

## What it does

- Extracts eMASCO descriptions/tasks and structured NOSS competency text.
- Classifies sentences as **ENV** (environmental), **GOV** (governance/compliance), or **NONE**.
- Uses the document section as a second model input.
- Aggregates evidence per NOSS CU or eMASCO occupation/profile.
- Displays sentence labels, confidence values, verdicts and CSV exports; the eMASCO analysis flow also provides attention visualisations.
- Retains research scripts for extraction, annotation support, augmentation, grouped evaluation and experiment analysis.

The implementation's `cu_code` field stores either a NOSS CU identifier or an eMASCO profile identifier. eMASCO profiles are not formally Competency Units.

## Architecture

```mermaid
flowchart TD
    A["Uploaded document"] --> B{"Document source"}
    B -->|NOSS| C["Extract text and sections per CU"]
    B -->|eMASCO| D["Extract description and tasks"]
    C --> E["Tokenised sentences and section features"]
    D --> E
    E --> F["GloVe 300D and BiLSTM attention classifier"]
    F --> G["ENV, GOV or NONE predictions"]
    G --> H["GOV pattern overrides"]
    H --> I["Aggregate environmental evidence"]
    I --> J["Verdict, evidence table and CSV"]
```

The neural model accepts a 100-token sequence and a five-dimensional one-hot section vector. The text branch uses GloVe embeddings, spatial dropout, a bidirectional LSTM with 96 units per direction, and custom attention. The resulting context vector is concatenated with the section vector and passed through a 64-unit dense layer and a three-class softmax head. Training uses a custom focal loss and a frozen-then-unfrozen embedding schedule.

### Project verdict rule

An analysis unit qualifies as GREEN when it contains **at least two predicted ENV sentences with confidence >= 0.50**. NOSS verdicts are computed per CU; a document is marked GREEN if any CU qualifies. eMASCO predictions are aggregated per occupation/profile.

This is the project's evidence-aggregation heuristic, informed by the MGTC framing. The numerical count and threshold should not be presented as an independently mandated MGTC certification rule.

The application also overrides some lower-confidence predictions to GOV when compliance patterns match. It assigns those overridden entries a display value of 0.70; that value is not a recalculated neural probability. Research evaluation scripts evaluate raw neural outputs rather than this complete postprocessing path.

## Reported evaluation

The final project thesis reports the following for the retained v5 dataset. These results have not been rerun as part of GitHub preparation.

| Evaluation | Accuracy | Macro F1 | Precision | Recall |
| --- | --- | --- | --- | --- |
| Sentence classification, grouped five-fold CV | 80.00% +/- 1.00% | 0.7709 +/- 0.0145 | - | - |
| Single-checkpoint held-out sentence test, n=635 | 80.79% | 0.7798 | - | - |
| GREEN/NOT-GREEN analysis-unit verdicts, n=58 | 91.4% | - | 97.1% | 89.5% |

The verdict reference labels are constructed by counting gold ENV sentence labels within each analysis unit. They are not an additional independently annotated occupation-certification dataset. The 91.4% figure is an analysis-unit result, not sentence accuracy.

The corpus contains 3,561 labelled sentences across 380 source-specific analysis units. Group-aware splitting keeps sentences sharing an analysis-unit identifier together, including augmented siblings where their parent identifiers are retained. The five-fold evaluation fits vocabulary separately within each fold. Hyperparameter search and final cross-validation use the same overall corpus; this is not a fully nested, independently held-out hyperparameter-selection evaluation.

An initial sentence-random split reported 86.7-87.6% accuracy before the grouping defect was identified. Those figures are historical and are not the final headline result. The Wave 2 expansion to 3,816 sentences was investigated and rejected because the targeted ENV-recall improvement was not obtained.

Sources: final thesis, Tables 3.1, 4.1, 4.3, 4.5 and 4.6. See the [research workflow](docs/RESEARCH_WORKFLOW.md) for code and reconstruction limits.

## Local setup: Windows

Target: Windows x64 with Python 3.10. The requirements use TensorFlow 2.15.1 and Keras 2.15. The application must load the converted `best_model_best_gov_tf215.keras` checkpoint. The older `best_model_best_gov.keras` archive fails to load directly across this version boundary; matching dependencies alone does not fix that serialization issue.

From the repository root, create an isolated environment using an installed Python 3.10:

```powershell
python -m venv .venv-github
.\.venv-github\Scripts\python.exe -m pip install --upgrade pip
.\.venv-github\Scripts\python.exe -m pip install -r requirements.txt
.\.venv-github\Scripts\python.exe -m pip check
```

Check `python --version` first. If your default Python is a different version, use the absolute path to a Python 3.10 executable for the first command. Activation is optional: the remaining commands explicitly select the isolated interpreter. Include `.venv-github/` in `.gitignore` before staging files.

The existing owner's `fyp_green` environment is preserved. Do not run the installation commands inside that existing environment.

### Required inference artifacts

Place the matching artifacts from the same trained run in `models/`:

| File | Purpose |
| --- | --- |
| `best_model_best_gov_tf215.keras` | TensorFlow 2.15 serialization copy of the trained classifier |
| `tokenizer.pkl` | Training vocabulary and token-ID mapping |
| `label_encoder.pkl` | Mapping between class IDs and label names |

The model files are supplied by the repository owner, not by the preparation ZIP. Do not substitute encoders from a different training run. GloVe source vectors, training CSV files and saved split arrays are not required to run inference with these artifacts.

The original `best_model_best_gov.keras` is retained as the source archive for provenance and optional migration. It is not the runtime model for the new environment. Conversion exports architecture JSON and NumPy tensors using the original environment, restores the same tensors in TensorFlow 2.15, and verifies them before saving and reloading the converted checkpoint. There was no retraining. The conversion does not newly establish the source dataset version or reproduce the thesis evaluation.

### Verify and run

```powershell
.\.venv-github\Scripts\python.exe scripts/verify_inference_setup.py
.\.venv-github\Scripts\python.exe -m streamlit run app/streamlit_app.py
```

The verifier defaults to the converted checkpoint and checks artifact presence, model input/output structure, class mapping, and a small raw-inference probe. It does not measure accuracy or test PDF extraction. Upload a known eMASCO PDF and a known NOSS PDF to verify the actual application flows. Full conversion checks are recorded by `scripts/migrate_checkpoint.py`; its report can be copied to `docs/model_compatibility.json` for provenance.

The live app reads text-based PDFs; it also contains handling for ZIP-wrapped eMASCO exports. It does not implement the offline extractor's Tesseract OCR fallback for scanned uploads.

Stop the local server with Ctrl+C. NLTK resources may be downloaded on first use. Full historical preprocessing also needs `punkt_tab`; optional WordNet resources are used by augmentation fallbacks. Details are in the workflow notes.

## Repository contents

| Path | Role |
| --- | --- |
| `app/streamlit_app.py` | Interactive inference dashboard |
| `scripts/` | Research workflow plus a non-training setup verifier |
| `models/` | The selected model and matching encoders |
| `docs/` | Workflow, setup and verification notes, with a demo screenshot |
| `requirements.txt` | Candidate inference dependencies |
| `requirements-research.txt` | Optional research dependencies |
| `data/`, `outputs/`, `archive/` | Local research material excluded from the initial publication by `.gitignore` |

## Research and limitations

The research scripts retain their historical names and working-directory assumptions. They are not an instruction to execute every numbered file in order. Several regenerate datasets, rewrite configuration, overwrite encoders or save into the deployed checkpoint paths. Read the [workflow notes](docs/RESEARCH_WORKFLOW.md) before running them.

Known limitations include section-dependent PDF layouts, joined-duty segmentation for some NOSS bullet forms, ENV/GOV ambiguity, boilerplate scope descriptions mistaken for environmental activity, single-annotator labels, uncalibrated confidence scores, and different sentence counts between NOSS CUs and eMASCO profiles. Attention highlights are model diagnostics rather than causal explanations.

The original v4-to-v4_clean transformation is not fully reconstructible from the retained scripts, and the excluded dataset/intermediate files are needed for historical training runs. The inference demonstration and the historical research reproduction have different prerequisites. Input documents and dataset redistribution remain subject to their source terms.

This prototype supports human review of occupational text. A successful local prediction is a runtime demonstration, not a new quantitative evaluation.
