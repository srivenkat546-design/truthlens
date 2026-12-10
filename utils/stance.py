"""Optional headline-reading model (natural language inference).

Keyword rules can tell that a headline mentions the same people as a claim.
They cannot tell whether the headline agrees with the claim. An NLI model can:
given a headline and a claim it estimates whether the headline supports the
claim (entailment), disputes it (contradiction) or neither (neutral).

The model is a ready-made, pretrained one. It is NOT trained by this project.
Run `python download_stance_model.py` once to save it into model/stance_nli/.
If that folder is absent, or PyTorch/Transformers are not installed, the app
falls back to the keyword rules and says so in the interface.
"""

from pathlib import Path
from typing import Dict, List, Optional, Tuple

from utils.constants import MODEL_DIR

STANCE_MODEL_DIR = MODEL_DIR / "stance_nli"
DEFAULT_STANCE_MODEL_NAME = "cross-encoder/nli-distilroberta-base"

# A headline must agree or disagree with the claim at least this strongly to change its label.
ENTAILMENT_THRESHOLD = 0.80
CONTRADICTION_THRESHOLD = 0.80

_CACHED: Dict[str, Tuple[Optional["StanceModel"], str]] = {}


class StanceModel:
    """Scores how a list of headlines relates to one claim."""

    method_name = "headline-reading model"

    def __init__(self, model_dir: Path, batch_size: int = 16, max_length: int = 128):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self._torch = torch
        self._tokenizer = AutoTokenizer.from_pretrained(model_dir)
        self._model = AutoModelForSequenceClassification.from_pretrained(model_dir)
        self._model.eval()
        self.batch_size, self.max_length = batch_size, max_length

        # Label order differs between NLI models, so read it from the model's own config.
        names = {int(i): str(label).lower() for i, label in self._model.config.id2label.items()}
        self._index = {}
        for key in ("entailment", "contradiction", "neutral"):
            matches = [i for i, label in names.items() if label.startswith(key[:6])]
            if len(matches) != 1:
                raise ValueError(f"Model labels {sorted(names.values())} do not include a single '{key}' label.")
            self._index[key] = matches[0]

    def score(self, claim: str, headlines: List[str]) -> List[Dict[str, float]]:
        """For each headline: probabilities that it supports, contradicts or is neutral to the claim."""
        torch = self._torch
        results: List[Dict[str, float]] = []
        with torch.no_grad():
            for start in range(0, len(headlines), self.batch_size):
                chunk = [str(h) for h in headlines[start:start + self.batch_size]]
                enc = self._tokenizer(
                    chunk, [claim] * len(chunk), truncation=True, max_length=self.max_length,
                    padding=True, return_tensors="pt",
                )
                probs = torch.softmax(self._model(**enc).logits, dim=-1)
                for row in probs:
                    results.append({key: float(row[i]) for key, i in self._index.items()})
        return results


def get_stance_model(model_dir: Path = STANCE_MODEL_DIR) -> Tuple[Optional[StanceModel], str]:
    """Return (model, "") if available, otherwise (None, plain-language reason). Loaded once per folder."""
    key = str(model_dir)
    if key not in _CACHED:
        model_dir = Path(model_dir)
        if not (model_dir / "config.json").exists():
            _CACHED[key] = (None, "Headline-reading model not installed (run: python download_stance_model.py).")
        else:
            try:
                _CACHED[key] = (StanceModel(model_dir), "")
            except ImportError:
                _CACHED[key] = (None, "PyTorch and Transformers are not installed (pip install -r requirements-ml.txt).")
            except Exception as exc:  # a broken model folder must not stop source checks
                _CACHED[key] = (None, f"Headline-reading model could not be loaded: {exc}")
    return _CACHED[key]


def reset_cache() -> None:
    """Forget loaded models (used after downloading a model, and by tests)."""
    _CACHED.clear()
