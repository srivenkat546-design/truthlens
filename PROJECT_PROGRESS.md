# TruthLens – Project Progress

## Current Capabilities
- **Multi-Granularity ML Detection:**
  - Full-article pipeline (`model/fake_news_pipeline.pkl`): Calibrated Linear SVM trained on 63,303 deduplicated WELFake articles (**96.55%** holdout accuracy, **96.89%** 5-fold group CV).
  - Short-headline/claim pipeline (`model/headline_pipeline.pkl`): Word + char_wb TF-IDF + Calibrated Linear SVM trained on 69,804 unique headlines/claims from WELFake titles + Constraint COVID-19 Real/Fake dataset (**87.12%** holdout accuracy, **0.9435** ROC-AUC).
- **Image OCR Support (`utils/ocr.py`):** RapidOCR + built-in Windows OCR fallback for screenshots and news clippings.
- **Live Fact & News Verification (`utils/verification.py`):** Google News RSS, Wikipedia Action API, GDELT 2.0 Doc API, plus optional Google Fact Check Tools API & GNews API.
- **Verdict & Clean UI (`utils/report.py`, `app.py`):** Color-coded Green (*Real / Good News*), Red (*Fake / Misleading News*), Amber (*Uncertain*), minimal layout without debug clutter, supporting both Text and Image tabs.
- **UI redesign (`ui/`, `app.py`):** design system, top navigation (News checker, Model insights, About), verdict panel, separate ML and source panels, evidence explorer, source-status reporting, responsive layout.
- **Backend rewrite (`utils/`):** source providers queried in parallel with a fixed result order, model feature names cached per pipeline, `.env` parsed once per change, provider crashes isolated, `wsj.com` / `washingtonpost.com` classification fixed, verdict explanation no longer implies a source search when none succeeded.
- **Stricter source matching (`utils/verification.py`, `utils/report.py`):** whole-word keyword matching, the claimed action must appear in the headline, sources older than 365 days are background only, two independent publishers (or a rated fact-check) are needed for "supported", headlines denying the action count as contradicting, and a real-like writing style no longer gives a Real verdict when the source search found no confirmation.
- **Optional transformer features:** `colab/train_transformer.py` fine-tunes DistilBERT for headlines on Colab (same held-out test rows as the TF-IDF model); `utils/transformer_predictor.py` loads it from `model/transformer_headline/` when present. `utils/stance.py` + `download_stance_model.py` add a pretrained headline-reading (NLI) model in `model/stance_nli/` that labels sources as supporting or contradicting. Both are optional; without them the app uses the TF-IDF models and keyword rules.
- **Rename and visual refresh:** product renamed to TruthLens; opening lens animation; liquid glass surfaces and motion throughout (`ui/theme.py`).
- **Automated Testing:** 69 `pytest` tests (3 of them are skipped when PyTorch is not installed).
