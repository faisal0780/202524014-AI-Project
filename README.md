# Predicting Student Academic Performance

MSC 520 – Artificial Intelligence | Fahad Bin Sultan University | Fall 2026

**Status: working pilot / AI-assisted draft for student verification.** This project predicts whether a student is at risk of failing mathematics (G3 < 10 out of 20) after second-period grades become available. Random Forest and a small multilayer perceptron are compared against a simple G2 < 10 rule. The research question is whether model complexity improves risk detection over this strong baseline.

## Setup and execution

Python 3.13.5 was used. A regular CPU is sufficient; no GPU is required. A machine with 4 GB RAM is a reasonable starting point. From the repository root:

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
python src/train.py
```

The included experiment uses 120 real, manually transcribed UCI mathematics records; see `data/README.md` for provenance, row ranges, limitations and full-data instructions. Run `python src/train.py --full` or `python src/train.py --csv PATH` for the full dataset. Report and slides reflect only the pilot; update them after any new experiment. The split is stratified 80/20 with seed 42. Five-fold cross-validation tunes F1 on training data, then the held-out test set is evaluated. Positive class = at risk.

## Measured pilot results (24 held-out records)

| Model | Accuracy | Precision | Recall | F1 | AUROC |
|---|---:|---:|---:|---:|---:|
| G2 rule | .917 | .875 | .875 | .875 | .949 |
| Random Forest | .917 | .875 | .875 | .875 | .953 |
| Neural Network | .833 | .833 | .625 | .714 | .906 |

The forest ties the simple rule on classification metrics; the neural network misses more at-risk students. Confidence intervals are wide. There is no established advantage for deploying the more complex forest.

## Repository

- `src/train.py` – commented training and evaluation program
- `data/README.md` – source, license, extraction and download instructions
- `requirements.txt` – dependency versions
- `results/` – actual metrics, grid search logs, audit, plots and experiment metadata
- `report/` – technical PDF draft
- `slides/` – nine-slide presentation draft

## Academic integrity and disclosure

This draft, code, selected data transcription, report and slides were prepared with OpenAI ChatGPT assistance. The student must independently review the code and data, reproduce results, verify citations, revise the report and disclose the actual assistance received. No claim of independent student authorship or historical commits is made. No GitHub repository has been created or submitted. The instructor requires individual work; verify that the intended use of this draft is allowed. Libraries are NumPy, pandas, scikit-learn and Matplotlib; no pretrained models are used. Dataset license is CC BY 4.0; see data/README.md.

## GitHub submission

Create an individual repository, grant instructor access if private, upload the project files, and commit actual work with accurate dates. Once verified, tag the final version (e.g. `v1.0`), then submit the accessible URL. Do not fabricate progressive commits. Deadline in the assignment: 15 December 2026.
