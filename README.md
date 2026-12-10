# TruthLens

**AI fake news detection and fact verification.** Paste a headline or article, or upload a screenshot of a news post. TruthLens scores how the text is written with a trained machine-learning model, searches live news, encyclopedia and fact-check sources, and gives one verdict with the evidence linked.

![TruthLens home screen](docs/images/home.png)

> TruthLens gives a starting point, not a final ruling. A writing-style score reflects language patterns, not whether a statement is true. Always open the linked sources before sharing a claim.

---

## How it works

| Step | What happens |
|---|---|
| 1. Input | Text (headline or full article) or an image (PNG, JPG, JPEG, WEBP) |
| 2. Read the text | Images are read with RapidOCR (Windows built-in OCR as a fallback); the user can edit the extracted text |
| 3. Writing-style score | Under 30 words goes to the headline model; 30 words or more to the full-article model |
| 4. Live source check | Google News RSS, Wikipedia and GDELT are searched at the same time (optional: Google Fact Check, GNews) |
| 5. Verdict | Real / Good news, Fake / Misleading news, or Uncertain, with linked evidence and a downloadable report |

When live sources clearly support or contradict a claim, they decide the verdict. The writing-style score is only the fallback, and the app says so when it is used.

![Analysis result](docs/images/results.png)
*Sample result. The source results in this screenshot were simulated for the screenshot; in normal use they come from live searches.*

---

## Models and results

Both models are scikit-learn pipelines trained on an ordinary CPU. All figures below are read from `model/evaluation_report.json` and `model/headline_evaluation_report.json`.

### Full-article model (`model/fake_news_pipeline.pkl`)

- **Data:** 63,303 WELFake articles after removing duplicates (34,519 real, 28,784 fake); 50,641 for training, 12,662 held out.
- **Features:** TF-IDF of words and word pairs, top 50,000 terms, sublinear term frequency.
- **Models compared:** Logistic Regression, Multinomial Naive Bayes, Linear SVM (with sigmoid calibration). The calibrated Linear SVM was selected.

| Model | Accuracy | Macro F1 | ROC-AUC | 5-fold CV accuracy |
|---|---:|---:|---:|---:|
| Multinomial Naive Bayes | 87.07% | 0.8701 | 0.9386 | 87.26% |
| Logistic Regression | 95.51% | 0.9547 | 0.9917 | 95.78% |
| **Calibrated Linear SVM (selected)** | **96.55%** | **0.9652** | **0.9951** | **96.89%** |

### Headline and short-claim model (`model/headline_pipeline.pkl`)

- **Data:** 69,804 unique texts (61,652 WELFake headlines + 8,152 Constraint COVID-19 claims); 55,843 for training, 13,961 held out.
- **Features:** word TF-IDF (40,000 terms) joined with 3 to 5 letter TF-IDF (35,000 features).
- **Classifier:** Linear SVM (C = 0.8, balanced class weights) with sigmoid calibration.

| Measure | Value |
|---|---:|
| Accuracy | 87.12% |
| Macro F1 | 0.8691 |
| ROC-AUC | 0.9435 |
| Accuracy on WELFake headlines | 86.98% |
| Accuracy on COVID-19 claims | 88.22% |

### How leakage was prevented

Articles that share a title or a body are grouped first (62,142 groups), and the data is split by group with `StratifiedGroupKFold`, so copies of one story never land in both training and test sets. The measured overlap is 0.

![Model insights page](docs/images/model-insights.png)

---

## Limits

- **Writing style is not truth.** On 798 LIAR statements (PolitiFact, labelled by truth) that it never saw, the headline model scored **50.0%**. Always answering "real" would score 57.6%.
- The true headline "NASA confirms discovery of water ice on the sunlit surface of the Moon" scores 85.3% fake-like.
- Test sets come from the same collections as the training data; accuracy on current news has not been measured and is likely lower.
- Source stance labels come from keyword rules on headlines; full articles are not read.
- English only.

---

## Quick start

Requires Python 3.10 or newer.

**Windows (PowerShell)**
```powershell
git clone https://github.com/<your-username>/truthlens.git
cd truthlens
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```

**macOS / Linux**
```bash
git clone https://github.com/<your-username>/truthlens.git
cd truthlens
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

The app opens at http://localhost:8501. The trained models are included, so no dataset download is needed to run it.

**Optional API keys:** copy `.env.example` to `.env` and add a Google Fact Check Tools key and/or a GNews key. Never commit `.env`.

**Run the tests**
```bash
python -m pytest
```
69 tests; without PyTorch installed, 66 run and 3 are skipped.

**Retrain the models** (needs the datasets, see [data/README.md](data/README.md))
```bash
python train_model.py
python train_headline_model.py
```

---

## Datasets

| Dataset | Used for | Source |
|---|---|---|
| WELFake (72,134 articles) | Both models | [Zenodo record 4561253](https://doi.org/10.5281/zenodo.4561253) |
| Constraint@AAAI 2021 COVID-19 (8,560 claims) | Headline model | [Official repository](https://github.com/parthpatwa/covid19-fake-news-detection) |
| LIAR (test split) | Outside check only | [W. Y. Wang, UCSB](https://www.cs.ucsb.edu/~william/data/liar_dataset.zip) |

`WELFake_Dataset.csv` (245 MB) is larger than GitHub's 100 MB file limit and is not in this repository. Download instructions are in [data/README.md](data/README.md).

---

## Project structure

```text
truthlens/
├── app.py                      Streamlit app (pages, layout, interaction)
├── ui/
│   ├── theme.py                Design tokens and stylesheet (liquid glass, intro animation)
│   └── components.py           Reusable HTML components
├── utils/
│   ├── preprocessing.py        Text cleaning, duplicate grouping
│   ├── predictor.py            Model loading, routing, prediction
│   ├── verification.py         Live source search and stance rules
│   ├── report.py               Verdict logic and Markdown report
│   ├── ocr.py                  Text extraction from images
│   ├── stance.py               Optional headline-reading (NLI) model
│   └── transformer_predictor.py  Optional fine-tuned transformer
├── model/                      Trained models (.pkl) and evaluation reports (.json)
├── data/                       Constraint and LIAR files; see data/README.md for WELFake
├── tests/                      pytest suite
├── colab/                      Optional DistilBERT training on Google Colab (not yet run)
├── static/fonts/               Manrope and Inter (SIL Open Font License)
├── docs/                       Screenshots and project summary
├── train_model.py              Trains the full-article model
├── train_headline_model.py     Trains the headline model
├── download_stance_model.py    Downloads the optional headline-reading model
├── requirements.txt            App dependencies
└── requirements-ml.txt         Optional PyTorch / Transformers dependencies
```

## Built with

Python, Streamlit, scikit-learn, pandas, NumPy, joblib, RapidOCR, requests, pytest.

## Project summary

A full write-up of the tools, data, training settings and results is in [docs/TruthLens_Project_Summary.pdf](docs/TruthLens_Project_Summary.pdf) and [docs/project-summary.html](docs/project-summary.html).
