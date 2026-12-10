"""Download the pretrained headline-reading (NLI) model once and save it into model/stance_nli/.

    pip install -r requirements-ml.txt
    python download_stance_model.py

This needs an internet connection the first time (about 330 MB). After that the
app loads the model from the local folder and never downloads anything itself.
The model is cross-encoder/nli-distilroberta-base (Apache 2.0 licence), trained
by its authors on the SNLI and MultiNLI datasets. This project does not train it.
"""

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

from utils.stance import DEFAULT_STANCE_MODEL_NAME, STANCE_MODEL_DIR, StanceModel, reset_cache


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", default=DEFAULT_STANCE_MODEL_NAME, help="Hugging Face NLI model name")
    ap.add_argument("--output-dir", type=Path, default=STANCE_MODEL_DIR)
    args = ap.parse_args()

    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    print(f"Downloading {args.model} ...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForSequenceClassification.from_pretrained(args.model)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(args.output_dir, safe_serialization=True)
    tokenizer.save_pretrained(args.output_dir)
    (args.output_dir / "source.json").write_text(
        json.dumps(
            {
                "source_model": args.model,
                "downloaded_at_utc": datetime.now(timezone.utc).isoformat(),
                "labels": {str(k): v for k, v in model.config.id2label.items()},
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Saved to {args.output_dir}", flush=True)

    # Quick self-check so a wrong model is caught now, not in the middle of an analysis.
    reset_cache()
    stance = StanceModel(args.output_dir)
    claim = "The prime minister is resigning"
    examples = [
        "Prime minister announces resignation",
        "Prime minister says he will not resign",
        "Prime minister opens new school",
    ]
    for headline, scores in zip(examples, stance.score(claim, examples)):
        print(
            f"  {headline!r}: supports {scores['entailment']:.2f} | "
            f"disputes {scores['contradiction']:.2f} | neutral {scores['neutral']:.2f}"
        )
    print("Done. Restart the app to use the headline-reading model.", flush=True)


if __name__ == "__main__":
    main()
