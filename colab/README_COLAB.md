# Training the headline transformer on Google Colab

This trains a larger model (DistilBERT, about 66 million weights) for headlines and short
claims. It replaces the TF-IDF + SVM headline model in the app once you copy it back.

What it will and will not do:
- It can learn writing patterns better than the TF-IDF model.
- It cannot know whether a claim is true. No amount of training on these datasets gives it
  knowledge of current events. Source checking does that job.

## Steps

1. On your laptop, in the project folder:
   ```powershell
   python colab/make_colab_bundle.py
   ```
   This writes `colab_bundle.zip` (a few MB).
2. Open https://colab.research.google.com, choose **File > Upload notebook**, and pick
   `colab/train_on_colab.ipynb`.
3. Choose **Runtime > Change runtime type > T4 GPU**.
4. Run the cells from top to bottom. Upload `colab_bundle.zip` when asked.
5. The last cell downloads `transformer_headline.zip`. Unzip it into the project's `model/`
   folder, so that this file exists: `model/transformer_headline/config.json`.
6. On your laptop, install the libraries the model needs (once):
   ```powershell
   pip install torch --index-url https://download.pytorch.org/whl/cpu
   pip install -r requirements-ml.txt
   ```
7. Run the app: `streamlit run app.py`. The writing-style panel will say
   "(fine-tuned transformer)" and the Model insights page will show the measured results.

To go back to the TF-IDF model, delete or rename the `model/transformer_headline` folder.

## The headline-reading model (no training needed)

This is a separate, ready-made model that compares each news headline with your claim and
decides whether the headline supports it, disputes it, or neither.

```powershell
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-ml.txt
python download_stance_model.py
```

It downloads about 330 MB once into `model/stance_nli/`. After that the source panel shows
"Headlines read by model". Delete that folder to return to keyword matching.

## Data used

| Dataset | Rows after cleaning | Use |
|---|---|---|
| WELFake headlines | 61,652 | training and held-out test |
| Constraint COVID-19 claims | 8,152 | training and held-out test |
| LIAR test statements (clear true / clear false) | 798 | external check only, never trained on |

ISOT was checked as an extra source: 38,670 of its 38,675 unique headlines are already inside
WELFake, so it adds 5 new rows and is not used.
