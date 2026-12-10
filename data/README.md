# Data

The app runs without any files in this folder: the trained models are already in `model/`.
The datasets are only needed to retrain the models or to rerun the outside check.

## WELFake (not included)

`WELFake_Dataset.csv` is 245 MB, above GitHub's 100 MB file limit, so it is not in this repository.

1. Download it from Zenodo: https://doi.org/10.5281/zenodo.4561253
2. Save it here as `data/WELFake_Dataset.csv`.

Citation: P. K. Verma, P. Agrawal, I. Amorim and R. Prodan, "WELFake: Word Embedding Over Linguistic Features for Fake News Detection," IEEE Transactions on Computational Social Systems, 2021.

**Label note.** The Zenodo page describes the labels as 0 = fake, 1 = real. The file itself shows the opposite, and this project uses **0 = real, 1 = fake**. Checked on the downloaded file:

| Label | Rows | Articles with a "(Reuters)" dateline | Titles containing "[VIDEO]" or "(VIDEO)" |
|---|---:|---:|---:|
| 0 | 35,028 | 21,266 | 3 |
| 1 | 37,106 | 16 | 7,949 |

## Constraint@AAAI 2021 COVID-19 fake news (included)

`Constraint_Train.csv` (6,420 rows) and `Constraint_Val.csv` (2,140 rows), labels `real` / `fake`.
Source: https://github.com/parthpatwa/covid19-fake-news-detection

Citation: P. Patwa et al., "Fighting an Infodemic: COVID-19 Fake News Dataset," 2020, arXiv:2011.03327.

## LIAR (included, `data/liar/`)

PolitiFact statements with six truth labels. Only the test split is used, and only as an outside check; it is never used for training.
Source: https://www.cs.ucsb.edu/~william/data/liar_dataset.zip

Citation: W. Y. Wang, "'Liar, Liar Pants on Fire': A New Benchmark Dataset for Fake News Detection," ACL 2017.
