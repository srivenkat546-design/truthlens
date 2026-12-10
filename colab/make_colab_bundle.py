"""Create colab_bundle.zip: the small set of files Google Colab needs to train the headline transformer.

    python colab/make_colab_bundle.py

The full WELFake file is about 245 MB, but headline training only reads its "title" and
"label" columns. The bundle therefore carries a slim copy with just those two columns
(same rows, same order), which keeps the upload to a few MB.
"""

from pathlib import Path
import sys
import zipfile

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd

BUNDLE = PROJECT_ROOT / "colab_bundle.zip"
COPY_AS_IS = [
    "colab/train_transformer.py",
    "train_headline_model.py",
    "utils/__init__.py",
    "utils/constants.py",
    "utils/preprocessing.py",
    "data/Constraint_Train.csv",
    "data/Constraint_Val.csv",
    "data/liar/test.tsv",
    "model/headline_pipeline.pkl",
]


def main() -> None:
    slim = pd.read_csv(PROJECT_ROOT / "data" / "WELFake_Dataset.csv", usecols=["title", "label"])
    with zipfile.ZipFile(BUNDLE, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("data/WELFake_Dataset.csv", slim.to_csv(index=False))
        for rel in COPY_AS_IS:
            path = PROJECT_ROOT / rel
            if path.exists():
                zf.write(path, rel)
            elif rel == "utils/__init__.py":
                zf.writestr(rel, "")
            else:
                print(f"skipped (not found): {rel}")
    print(f"Wrote {BUNDLE} ({BUNDLE.stat().st_size / 1024 / 1024:.1f} MB)")


if __name__ == "__main__":
    main()
