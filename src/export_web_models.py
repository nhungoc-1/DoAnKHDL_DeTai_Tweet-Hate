"""Export trained EN & VI sklearn pipelines and metadata to compact JSON files for 100% static GitHub Pages inference."""

from __future__ import annotations

import json
import math
import os
import re
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import pyvi

from src.clean import STOPWORDS_SET, _LEMMATIZER
from src.predict import MultiPredictor, _extract_linear_coef
from src.utils import WORDS_TO_MASK, get_project_root
from src.vi_clean import (
    EN_COMMON_STOPWORDS,
    NOACCENT_PHRASE_MAP,
    NOACCENT_WORD_MAP,
    TEENCODE,
    VI_NOACCENT_SYLLABLES,
    load_vi_profanity_lexicon,
)

PROJECT_ROOT = get_project_root()
OUT_DIR = PROJECT_ROOT / "docs" / "models"


def build_en_lemma_map(en_vocab: dict[str, int]) -> dict[str, str]:
    """Build compact token -> lemma lookup covering all words observed in project splits plus WordNet inflections."""
    raw_words: set[str] = set()
    word_re = re.compile(r"[a-z']+")
    for rel in [
        "data/splits/train.csv",
        "data/splits/val.csv",
        "data/splits/test.csv",
        "data/real_world/real_world_labeled.csv",
    ]:
        p = PROJECT_ROOT / rel
        if p.exists():
            df = pd.read_csv(p)
            col = "text" if "text" in df.columns else df.columns[0]
            for txt in df[col].dropna().astype(str):
                for w in word_re.findall(txt.lower()):
                    if len(w) > 1:
                        raw_words.add(w)

    lemma_map: dict[str, str] = {}
    for tok in sorted(raw_words):
        lem = _LEMMATIZER.lemmatize(tok, pos="n")
        if lem == tok:
            lem = _LEMMATIZER.lemmatize(tok, pos="v")
        if lem != tok and lem in en_vocab:
            lemma_map[tok] = lem
    return lemma_map


def export_en_model() -> dict[str, Any]:
    """Export models/best_model.joblib (TfidfVectorizer + CalibratedClassifierCV) to docs/models/en_model.json."""
    pipe = joblib.load(PROJECT_ROOT / "models" / "best_model.joblib")
    thr_data = json.loads((PROJECT_ROOT / "models" / "threshold.json").read_text(encoding="utf-8"))
    threshold = float(thr_data.get("best_threshold", 0.315))

    vec = pipe.named_steps["tfidf"]
    clf = pipe.named_steps["clf"]
    avg_coef = _extract_linear_coef(clf)

    n_features = len(vec.vocabulary_)
    n_cc = len(clf.calibrated_classifiers_)
    coefs = np.zeros((n_cc, n_features), dtype=np.float64)
    calibrators = []

    for i, cc in enumerate(clf.calibrated_classifiers_):
        est = getattr(cc, "estimator", None) or getattr(cc, "base_estimator", None)
        cal = cc.calibrators[0]
        coefs[i] = np.asarray(est.coef_).ravel()
        calibrators.append(
            {
                "intercept": round(float(np.asarray(est.intercept_).ravel()[0]), 6),
                "a": round(float(cal.a_), 6),
                "b": round(float(cal.b_), 6),
            }
        )

    idf = np.asarray(vec.idf_).ravel()
    # Store [idf, w0, w1, w2, avg_w] rounded to 5 decimals for fast exact scoring + attribution
    vocab_out: dict[str, list[float]] = {}
    for term, idx in vec.vocabulary_.items():
        vocab_out[term] = [
            round(float(idf[idx]), 5),
            round(float(coefs[0, idx]), 5),
            round(float(coefs[1, idx]), 5),
            round(float(coefs[2, idx]), 5),
            round(float(avg_coef[idx]), 5) if avg_coef is not None else 0.0,
        ]

    lemma_map = build_en_lemma_map(vec.vocabulary_)

    en_payload = {
        "model_name": "models/best_model.joblib (Linear SVM Calibrated)",
        "threshold": round(threshold, 4),
        "ngram_min": int(vec.ngram_range[0]),
        "ngram_max": int(vec.ngram_range[1]),
        "calibrators": calibrators,
        "vocab": vocab_out,
        "lemma_map": lemma_map,
        "mask_words": sorted(WORDS_TO_MASK, key=len, reverse=True),
    }

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / "en_model.json"
    out_path.write_text(json.dumps(en_payload, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    print(f"[EN] Saved {out_path.name}: {out_path.stat().st_size / 1024:.1f} KB ({len(vocab_out)} terms, {len(lemma_map)} lemmas)")
    return en_payload


def export_vi_model() -> dict[str, Any]:
    """Export models/vi/best_vi_bin_a.joblib (FeatureUnion(word, char) + LogisticRegression) to docs/models/vi_model.json."""
    pipe = joblib.load(PROJECT_ROOT / "models" / "vi" / "best_vi_bin_a.joblib")
    thr_data = json.loads((PROJECT_ROOT / "models" / "vi" / "threshold_vi_bin_a.json").read_text(encoding="utf-8"))
    threshold = float(thr_data.get("best_threshold", 0.645))

    fu = pipe.named_steps["tfidf"]
    tmap = dict(fu.transformer_list)
    wv = tmap["word"]
    cv = tmap["char"]
    clf = pipe.named_steps["clf"]

    coef = np.asarray(clf.coef_).ravel()
    intercept = float(np.asarray(clf.intercept_).ravel()[0])

    n_word = len(wv.vocabulary_)
    w_idf = np.asarray(wv.idf_).ravel()
    word_vocab: dict[str, list[float]] = {}
    for term, idx in wv.vocabulary_.items():
        word_vocab[term] = [
            round(float(w_idf[idx]), 5),
            round(float(coef[idx]), 5),
        ]

    c_idf = np.asarray(cv.idf_).ravel()
    char_vocab: dict[str, list[float]] = {}
    for ngram, idx in cv.vocabulary_.items():
        char_vocab[ngram] = [
            round(float(c_idf[idx]), 5),
            round(float(coef[n_word + idx]), 5),
        ]

    # Collect compound words (space-separated -> underscore-joined) from ViHSD segmented splits + word_vocab + pyvi
    compounds_set: set[str] = set()
    for term in wv.vocabulary_:
        if "_" in term and " " not in term:
            compounds_set.add(term.replace("_", " "))

    for rel in ["data/splits_vi/train.csv", "data/splits_vi/dev.csv", "data/splits_vi/test.csv"]:
        p = PROJECT_ROOT / rel
        if p.exists():
            df = pd.read_csv(p, usecols=["text_clean_seg"])
            for txt in df["text_clean_seg"].dropna().astype(str):
                for tok in txt.split():
                    if "_" in tok and 2 <= tok.count("_") + 1 <= 4:
                        compounds_set.add(tok.replace("_", " "))

    vi_lex = sorted(load_vi_profanity_lexicon(), key=len, reverse=True)

    vi_payload = {
        "model_name": "models/vi/best_vi_bin_a.joblib (Logistic Regression word+char)",
        "threshold": round(threshold, 4),
        "intercept": round(intercept, 6),
        "word_vocab": word_vocab,
        "char_vocab": char_vocab,
        "compounds": sorted(compounds_set),
        "teencode": TEENCODE,
        "noaccent_phrases": NOACCENT_PHRASE_MAP,
        "noaccent_words": NOACCENT_WORD_MAP,
        "vi_noaccent_syllables": sorted(VI_NOACCENT_SYLLABLES),
        "en_common_stopwords": sorted(EN_COMMON_STOPWORDS),
        "mask_words": vi_lex,
    }

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / "vi_model.json"
    out_path.write_text(json.dumps(vi_payload, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    print(
        f"[VI] Saved {out_path.name}: {out_path.stat().st_size / 1024:.1f} KB "
        f"({len(word_vocab)} word, {len(char_vocab)} char, {len(compounds_set)} compounds)"
    )
    return vi_payload


def export_meta_and_samples() -> None:
    """Export real-world 100-row sample sets and official evaluation tables/metrics for Tab 2 & Tab 3."""
    en_rw_path = PROJECT_ROOT / "data" / "real_world" / "real_world_labeled.csv"
    vi_rw_path = PROJECT_ROOT / "data" / "real_world" / "vi_real_world_labeled.csv"

    samples_en = []
    if en_rw_path.exists():
        df_en = pd.read_csv(en_rw_path).head(100)
        for r in df_en.itertuples():
            samples_en.append({"id": int(getattr(r, "id", 0)), "source": str(getattr(r, "source", "")), "text": str(getattr(r, "text", ""))})

    samples_vi = []
    if vi_rw_path.exists():
        df_vi = pd.read_csv(vi_rw_path).head(100)
        for r in df_vi.itertuples():
            samples_vi.append({"id": int(getattr(r, "id", 0)), "source": str(getattr(r, "source", "")), "text": str(getattr(r, "text", ""))})

    mc_en = json.loads((PROJECT_ROOT / "models" / "model_card.json").read_text(encoding="utf-8"))
    ft_en = json.loads((PROJECT_ROOT / "reports" / "final_test_metrics.json").read_text(encoding="utf-8"))
    comp_en = pd.read_csv(PROJECT_ROOT / "reports" / "model_comparison.csv").to_dict(orient="records")

    mc_vi = json.loads((PROJECT_ROOT / "models" / "vi" / "vi_model_card.json").read_text(encoding="utf-8"))
    ft_vi = json.loads((PROJECT_ROOT / "reports" / "vi_final_test_metrics.json").read_text(encoding="utf-8"))
    comp_vi = pd.read_csv(PROJECT_ROOT / "reports" / "vi_model_comparison.csv").to_dict(orient="records")

    payload = {
        "samples_en_100": samples_en,
        "samples_vi_100": samples_vi,
        "en_stats": {
            "model_card": mc_en,
            "final_test": ft_en,
            "comparison": comp_en,
        },
        "vi_stats": {
            "model_card": mc_vi,
            "final_test": ft_vi,
            "comparison": comp_vi,
        },
    }
    out_path = OUT_DIR / "meta_and_samples.json"
    out_path.write_text(json.dumps(payload, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    print(f"[META] Saved {out_path.name}: {out_path.stat().st_size / 1024:.1f} KB")


def verify_parity(en_payload: dict[str, Any], vi_payload: dict[str, Any]) -> None:
    """Verify mathematical parity between exported JSON weights and sklearn MultiPredictor."""
    mp = MultiPredictor()

    def score_en_json(cleaned: str) -> float:
        toks = re.findall(r"(?u)\b\w\w+\b", cleaned)
        counts: dict[str, int] = {}
        n = len(toks)
        for k in range(1, 4):
            for i in range(n - k + 1):
                ng = " ".join(toks[i : i + k])
                if ng in en_payload["vocab"]:
                    counts[ng] = counts.get(ng, 0) + 1
        if not counts:
            # Empty vector -> decision = intercept
            probs = []
            for cal in en_payload["calibrators"]:
                dec = cal["intercept"]
                probs.append(1.0 / (1.0 + math.exp(cal["a"] * dec + cal["b"])))
            return sum(probs) / len(probs)

        norm_sq = 0.0
        raw_tf: dict[str, float] = {}
        for ng, c in counts.items():
            v = (1.0 + math.log(c)) * en_payload["vocab"][ng][0]
            raw_tf[ng] = v
            norm_sq += v * v
        inv_norm = 1.0 / math.sqrt(norm_sq)

        probs = []
        for ci, cal in enumerate(en_payload["calibrators"]):
            dec = cal["intercept"]
            for ng, v in raw_tf.items():
                dec += (v * inv_norm) * en_payload["vocab"][ng][1 + ci]
            probs.append(1.0 / (1.0 + math.exp(cal["a"] * dec + cal["b"])))
        return sum(probs) / len(probs)

    def score_vi_json(cleaned: str) -> float:
        toks = re.findall(r"(?u)\b\w+\b", cleaned)
        w_counts: dict[str, int] = {}
        n = len(toks)
        for k in range(1, 3):
            for i in range(n - k + 1):
                ng = " ".join(toks[i : i + k])
                if ng in vi_payload["word_vocab"]:
                    w_counts[ng] = w_counts.get(ng, 0) + 1

        logit = vi_payload["intercept"]
        if w_counts:
            norm_sq = 0.0
            w_tf: dict[str, float] = {}
            for ng, c in w_counts.items():
                v = (1.0 + math.log(c)) * vi_payload["word_vocab"][ng][0]
                w_tf[ng] = v
                norm_sq += v * v
            inv_norm = 1.0 / math.sqrt(norm_sq)
            for ng, v in w_tf.items():
                logit += (v * inv_norm) * vi_payload["word_vocab"][ng][1]

        c_counts: dict[str, int] = {}
        for w in cleaned.split():
            pw = f" {w} "
            L = len(pw)
            for k in range(2, 6):
                for i in range(L - k + 1):
                    cg = pw[i : i + k]
                    if cg in vi_payload["char_vocab"]:
                        c_counts[cg] = c_counts.get(cg, 0) + 1

        if c_counts:
            norm_sq = 0.0
            c_tf: dict[str, float] = {}
            for cg, c in c_counts.items():
                v = (1.0 + math.log(c)) * vi_payload["char_vocab"][cg][0]
                c_tf[cg] = v
                norm_sq += v * v
            inv_norm = 1.0 / math.sqrt(norm_sq)
            for cg, v in c_tf.items():
                logit += (v * inv_norm) * vi_payload["char_vocab"][cg][1]

        return 1.0 / (1.0 + math.exp(-logit))

    test_cases = [
        ("Just finished reading an amazing book on machine learning and natural language processing with my friends!", "en"),
        ("Women do not belong in leadership or engineering roles because they are too emotional and inferior to men.", "en"),
        ("Đội tuyển bóng đá Việt Nam hôm qua thi đấu rất nỗ lực và đoàn kết, chúc mừng các cầu thủ trẻ!", "vi"),
        ("Đúng là lũ súc vật óc chó vô học, sống chỉ làm rác rưởi bẩn xã hội chứ không được tích sự gì!", "vi"),
        ("thang oc cho nay ngu dot va mat day kinh khung cut khoi day ngay", "vi"),
    ]

    max_diff = 0.0
    for txt, lg in test_cases:
        res_py = mp.predict(txt, lang=lg)
        sc_py = res_py["score"]
        sc_js = score_en_json(res_py["clean_text"]) if lg == "en" else score_vi_json(res_py["clean_text"])
        diff = abs(sc_py - sc_js)
        max_diff = max(max_diff, diff)
        print(f"  [{lg.upper()}] py={sc_py:.4f} vs json={sc_js:.4f} (diff={diff:.6f}) | label={res_py['label']}")

    assert max_diff < 5e-4, f"Score mismatch too large: {max_diff}"
    print(f"[OK] Parity verified! Max score difference = {max_diff:.6f}")


if __name__ == "__main__":
    en_p = export_en_model()
    vi_p = export_vi_model()
    export_meta_and_samples()
    verify_parity(en_p, vi_p)
