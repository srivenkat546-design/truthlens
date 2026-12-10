"""Tests for the two optional transformer features.

Part 1 needs no extra libraries: it checks how a headline-reading model's scores are turned
into Supporting / Contradicting labels, using a scripted stand-in for the model.
Part 2 is skipped unless PyTorch and Transformers are installed: it builds tiny, untrained
models on the fly to check that saving, loading and prediction work. Their outputs are
meaningless; only the plumbing is tested.
"""

import json

import pytest

from tests.test_verification import DummyResponse
from utils import stance, verification
from utils.verification import OUTCOME_CONTRADICTED, OUTCOME_INSUFFICIENT, OUTCOME_SUPPORTED, verify_claim

CLAIM = "prime minister modi is quitting the prime minister role"
RECENT, OLD = "Tue, 01 Dec 2026 10:00:00 GMT", "Wed, 05 Jun 2024 10:00:00 GMT"


def _rss(entries):
    body = "".join(
        f"<item><title>{t} - {s}</title><link>https://example.org/{i}</link>"
        f'<pubDate>{date}</pubDate><source url="https://{d}">{s}</source></item>'
        for i, (t, s, d, date) in enumerate(entries)
    )
    resp = DummyResponse(200, {})
    resp.content = f"<rss><channel>{body}</channel></rss>".encode()
    return resp


class ScriptedStance:
    """Stand-in for the NLI model: returns the scores listed for each headline keyword."""

    def __init__(self, rules):
        self.rules, self.calls = rules, []

    def score(self, claim, headlines):
        self.calls.append((claim, list(headlines)))
        out = []
        for h in headlines:
            e, c = next((v for k, v in self.rules.items() if k in h.lower()), (0.05, 0.05))
            out.append({"entailment": e, "contradiction": c, "neutral": max(0.0, 1 - e - c)})
        return out


def _verify(entries, model, monkeypatch, tmp_path):
    monkeypatch.delenv("GOOGLE_FACT_CHECK_API_KEY", raising=False)
    monkeypatch.delenv("GNEWS_API_KEY", raising=False)
    get = lambda url, **kw: _rss(entries) if "news.google" in url else DummyResponse(200, {})
    return verify_claim(CLAIM, http_get=get, env_path=tmp_path / ".env", stance_model=model)


# ----------------------------------------------------------------- part 1: label logic
def test_model_scores_decide_labels_and_method_is_reported(monkeypatch, tmp_path):
    model = ScriptedStance({"resigns": (0.95, 0.01), "will stay": (0.02, 0.93), "teachers": (0.03, 0.02)})
    result = _verify(
        [
            ("Modi resigns as Prime Minister", "Reuters", "reuters.com", RECENT),
            ("Narendra Modi resigns from Prime Minister role", "BBC News", "bbc.com", RECENT),
            ("Prime Minister Modi praises role of teachers", "The Hindu", "thehindu.com", RECENT),
        ],
        model, monkeypatch, tmp_path,
    )
    assert result.stance_method == "headline-reading model" and result.stance_note == ""
    assert len(result.supporting_evidence) == 2 and result.assessment_outcome == OUTCOME_SUPPORTED
    assert [e.title for e in result.contextual_evidence] == ["Prime Minister Modi praises role of teachers"]
    assert "Headline-reading model: supports 0.95" in result.supporting_evidence[0].relevance_reason
    assert model.calls[0][0] == result.extracted_claim  # each headline is compared with the claim


def test_model_catches_a_denial_the_keyword_rules_would_miss(monkeypatch, tmp_path):
    # "will stay" contains no negation cue and no fact-check wording.
    entries = [
        ("Prime Minister Modi will stay in role, party says", "Reuters", "reuters.com", RECENT),
        ("Modi will stay on as Prime Minister, quitting talk dismissed by aides", "BBC News", "bbc.com", RECENT),
    ]
    with_model = _verify(entries[:1], ScriptedStance({"will stay": (0.02, 0.93)}), monkeypatch, tmp_path)
    assert len(with_model.contradicting_evidence) == 1 and with_model.assessment_outcome == OUTCOME_CONTRADICTED
    without_model = _verify(entries[:1], None, monkeypatch, tmp_path)
    assert without_model.stance_method == "keyword rules" and without_model.contradicting_evidence == []


def test_source_quality_and_recency_rules_still_apply_with_the_model(monkeypatch, tmp_path):
    model = ScriptedStance({"resigns": (0.97, 0.01)})
    result = _verify(
        [
            ("Modi resigns as Prime Minister", "Some Blog", "blog.example", RECENT),     # not a recognised source
            ("PM Modi resigns as Prime Minister", "The Hindu", "thehindu.com", OLD),      # too old
            ("Prime Minister Modi resigns", "Reuters", "reuters.com", RECENT),            # one valid publisher only
        ],
        model, monkeypatch, tmp_path,
    )
    assert [e.source_name for e in result.supporting_evidence] == ["Reuters"]
    assert result.assessment_outcome == OUTCOME_INSUFFICIENT  # still needs two independent publishers
    old = next(e for e in result.contextual_evidence if e.source_name == "The Hindu")
    assert "published more than 365 days ago" in old.relevance_reason


def test_scores_below_threshold_change_nothing_and_fact_check_wording_still_counts(monkeypatch, tmp_path):
    model = ScriptedStance({"resigns": (0.79, 0.10), "fact check": (0.10, 0.30)})
    result = _verify(
        [
            ("Modi resigns as Prime Minister", "Reuters", "reuters.com", RECENT),
            ("Fact check: Modi quitting Prime Minister role claim is false", "Alt News", "altnews.in", RECENT),
        ],
        model, monkeypatch, tmp_path,
    )
    assert result.supporting_evidence == []
    assert [e.source_name for e in result.contradicting_evidence] == ["Alt News"]


def test_a_failing_model_falls_back_to_keyword_labels(monkeypatch, tmp_path):
    class Broken:
        def score(self, claim, headlines):
            raise RuntimeError("boom")

    result = _verify(
        [("Modi resigns as Prime Minister", "Reuters", "reuters.com", RECENT),
         ("Prime Minister Modi quits role", "BBC News", "bbc.com", RECENT)],
        Broken(), monkeypatch, tmp_path,
    )
    assert result.stance_method == "keyword rules" and "RuntimeError" in result.stance_note
    assert result.assessment_outcome == OUTCOME_SUPPORTED  # keyword rules still produced labels


def test_missing_model_folder_is_reported_not_raised(tmp_path):
    stance.reset_cache()
    model, reason = stance.get_stance_model(tmp_path / "nothing_here")
    assert model is None and "download_stance_model.py" in reason
    from utils.transformer_predictor import load_transformer_headline

    clf, why = load_transformer_headline(tmp_path / "nothing_here")
    assert clf is None and "No fine-tuned transformer" in why


# ----------------------------------------------------------------- part 2: real loading code
def _tiny_model(folder, labels):
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    tokenizers = pytest.importorskip("tokenizers")
    from transformers import DistilBertConfig, DistilBertForSequenceClassification, PreTrainedTokenizerFast

    tok = tokenizers.BertWordPieceTokenizer(lowercase=True)
    tok.train_from_iterator(
        ["prime minister resigns from role", "council approves new metro line", "the minister will stay"] * 20,
        vocab_size=200, min_frequency=1,
    )
    fast = PreTrainedTokenizerFast(tokenizer_object=tok._tokenizer, unk_token="[UNK]", pad_token="[PAD]",
                                   cls_token="[CLS]", sep_token="[SEP]", mask_token="[MASK]")
    cfg = DistilBertConfig(vocab_size=fast.vocab_size, dim=32, hidden_dim=64, n_layers=1, n_heads=2,
                           max_position_embeddings=64, num_labels=len(labels))
    cfg.id2label, cfg.label2id = dict(enumerate(labels)), {v: k for k, v in enumerate(labels)}
    folder.mkdir(parents=True, exist_ok=True)
    DistilBertForSequenceClassification(cfg).save_pretrained(folder, safe_serialization=True)
    fast.save_pretrained(folder)
    return folder


def test_fine_tuned_headline_model_loads_and_plugs_into_predict_news(tmp_path):
    folder = _tiny_model(tmp_path / "transformer_headline", ["real", "fake"])
    (folder / "training_config.json").write_text(
        json.dumps({"max_length": 32, "calibration_temperature": 1.5, "base_model": "tiny-test"}), encoding="utf-8"
    )
    from utils.predictor import predict_news
    from utils.transformer_predictor import load_transformer_headline

    clf, reason = load_transformer_headline(folder)
    assert clf is not None and reason == "" and clf.temperature == 1.5
    probs = clf.predict_proba(["prime minister resigns", "council approves new metro line"])
    assert probs.shape == (2, 2) and abs(probs.sum(axis=1) - 1).max() < 1e-6

    result = predict_news("The prime minister resigns from the role today", "Auto", headline_pipeline=clf)
    assert result.success and abs(result.prob_real + result.prob_fake - 1) < 1e-6
    assert result.top_indicators == []  # no word-level indicators for a transformer


def test_stance_model_loads_from_a_folder_and_reads_its_own_label_order(tmp_path):
    # Labels deliberately in an unusual order: the loader must follow the model's config.
    folder = _tiny_model(tmp_path / "stance_nli", ["neutral", "contradiction", "entailment"])
    stance.reset_cache()
    model, reason = stance.get_stance_model(folder)
    assert model is not None and reason == ""
    assert model._index == {"entailment": 2, "contradiction": 1, "neutral": 0}
    scores = model.score("the prime minister resigns", ["prime minister resigns from role", "council approves metro"])
    assert len(scores) == 2
    for s in scores:
        assert set(s) == {"entailment", "contradiction", "neutral"} and abs(sum(s.values()) - 1) < 1e-5
    assert stance.get_stance_model(folder)[0] is model  # loaded once, then reused
    stance.reset_cache()


def test_stance_loader_rejects_a_model_without_nli_labels(tmp_path):
    folder = _tiny_model(tmp_path / "not_nli", ["real", "fake"])
    stance.reset_cache()
    model, reason = stance.get_stance_model(folder)
    assert model is None and "could not be loaded" in reason
    stance.reset_cache()
