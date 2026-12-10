"""Optional fine-tuned transformer for headlines and short claims.

If the folder model/transformer_headline/ exists (produced by
colab/train_transformer.py) and PyTorch + Transformers are installed, the app
uses this model for short text instead of the TF-IDF + SVM headline model.
If either is missing, the app keeps using the TF-IDF model. Nothing is
downloaded at run time.

The wrapper exposes the same small interface the rest of the code already
relies on (predict, predict_proba, classes_, named_steps), so
utils.predictor.predict_news works with it unchanged.
"""

import json
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

from utils.constants import LABEL_FAKE, LABEL_REAL, MODEL_DIR

TRANSFORMER_HEADLINE_DIR = MODEL_DIR / "transformer_headline"
TRANSFORMER_HEADLINE_REPORT = TRANSFORMER_HEADLINE_DIR / "evaluation_report.json"
_REQUIRED_FILES = ("config.json", "training_config.json")


class TransformerHeadlineClassifier:
    """Fine-tuned sequence classifier with a scikit-learn style interface."""

    display_name = "fine-tuned transformer"
    classes_ = [LABEL_REAL, LABEL_FAKE]
    named_steps: dict = {}  # no TF-IDF step, so word-level indicators are not available

    def __init__(self, model_dir: Path, batch_size: int = 16):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        model_dir = Path(model_dir)
        config = json.loads((model_dir / "training_config.json").read_text(encoding="utf-8"))
        self.max_length = int(config.get("max_length", 64))
        self.temperature = float(config.get("calibration_temperature", 1.0)) or 1.0
        self.base_model = str(config.get("base_model", "transformer"))
        self.batch_size = batch_size
        self._torch = torch
        self._tokenizer = AutoTokenizer.from_pretrained(model_dir)
        self._model = AutoModelForSequenceClassification.from_pretrained(model_dir)
        self._model.eval()
        if self._model.config.num_labels != 2:
            raise ValueError(f"Expected a 2-label model, found {self._model.config.num_labels} labels.")

    def predict_proba(self, texts: List[str]) -> np.ndarray:
        """Return an (n, 2) array of [real, fake] probabilities."""
        torch = self._torch
        texts = [str(t) for t in texts]
        out = np.zeros((len(texts), 2), dtype=np.float64)
        with torch.no_grad():
            for start in range(0, len(texts), self.batch_size):
                chunk = texts[start:start + self.batch_size]
                enc = self._tokenizer(
                    chunk, truncation=True, max_length=self.max_length, padding=True, return_tensors="pt"
                )
                logits = self._model(**enc).logits / self.temperature
                out[start:start + len(chunk)] = torch.softmax(logits, dim=-1).double().numpy()
        return out

    def predict(self, texts: List[str]) -> np.ndarray:
        return self.predict_proba(texts).argmax(axis=1)


def load_transformer_headline(
    model_dir: Path = TRANSFORMER_HEADLINE_DIR,
) -> Tuple[Optional[TransformerHeadlineClassifier], str]:
    """Return (classifier, "") when available, otherwise (None, plain-language reason)."""
    model_dir = Path(model_dir)
    if not model_dir.is_dir() or any(not (model_dir / name).exists() for name in _REQUIRED_FILES):
        return None, "No fine-tuned transformer found in model/transformer_headline/."
    try:
        return TransformerHeadlineClassifier(model_dir), ""
    except ImportError:
        return None, "PyTorch and Transformers are not installed (pip install -r requirements-ml.txt)."
    except Exception as exc:  # corrupted or incompatible files must not stop the app
        return None, f"The fine-tuned transformer could not be loaded: {exc}"
