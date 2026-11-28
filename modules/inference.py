"""
Inference Module for Multi-Branch Speech Deepfake Detection System
Loads the pre-trained Joblib bundle:
  - "model": Fused MLPClassifier (2370 dims)
  - "scaler": Fitted StandardScaler (2370 dims)
  - "view_models":
      - "acoustic": MLP on slice [0:830]
      - "phonetic": MLP on slice [830:1599]
      - "semantic": MLP on slice [1599:2367]
"""

import os
from pathlib import Path
import numpy as np
import joblib


# Canonical paths for the model bundle
PKL_LOCATIONS = [
    Path("models/deepfake_detector_asvspoof2021.pkl"),
    Path("deepfake_detector_asvspoof2021.pkl"),
    Path("../models/deepfake_detector_asvspoof2021.pkl"),
]

# Exact feature slice contracts matching dissertation training
VIEW_SLICES = {
    "acoustic": slice(0, 830),
    "phonetic": slice(830, 1599),
    "semantic": slice(1599, 2367),
    "consistency": slice(2367, 2370),
    "fused": slice(0, 2370),
}


def find_model_bundle_path():
    """Locates the pre-trained pickle file across standard directory paths."""
    for loc in PKL_LOCATIONS:
        if loc.exists() and loc.is_file():
            return loc.resolve()
    return None


def load_model_bundle(custom_path=None):
    """
    Loads the trained Joblib bundle.
    Returns:
        bundle (dict or None): Dictionary containing model, scaler, and view_models.
        status_msg (str): Information string describing load outcome.
    """
    path = Path(custom_path) if custom_path else find_model_bundle_path()
    if path is None or not path.exists():
        return None, f"Model bundle not found at {PKL_LOCATIONS[0]}. Operating in Demo Fallback Mode."
    
    try:
        bundle = joblib.load(path)
        # Validate expected keys
        if "model" not in bundle or "scaler" not in bundle:
            return None, f"Invalid bundle structure at {path}. Missing 'model' or 'scaler'."
        return bundle, f"Loaded pre-trained ASVspoof 2021 LA bundle from {path.name}"
    except Exception as e:
        return None, f"Error loading model bundle: {str(e)}"


def run_multi_branch_inference(feature_vector, bundle=None, channel_robust=False):
    """
    Executes multi-branch inference using the loaded model bundle.
    If bundle is None, returns an unavailable verdict without inventing a score.
    
    Args:
        feature_vector (np.ndarray): 1D array of shape (2370,)
        bundle (dict, optional): Loaded model dictionary
        
    Returns:
        results (dict): Structured inference breakdown including:
          - fused_prob_fake, fused_prob_real
          - acoustic_prob_fake, phonetic_prob_fake, semantic_prob_fake
          - verdict (fake, real, unavailable)
          - is_deepfake (bool or None when the model is unavailable)
          - verdict_title, verdict_badge
          - branch_badges
    """
    fused_vec = np.asarray(feature_vector, dtype=np.float32).reshape(1, -1)
    
    if bundle is not None and "model" in bundle and "scaler" in bundle:
        scaler = bundle["scaler"]
        fused_model = bundle["model"]
        view_models = bundle.get("view_models", {})
        
        # Scale features
        scaled_vec = scaler.transform(fused_vec)
        
        # 1. Branch-specific predictions from specialized view models
        # Acoustic View: slice [0:830] (MFCC + Spectral + HuBERT L2)
        if "acoustic" in view_models:
            ac_model = view_models["acoustic"]
            ac_prob_fake = float(ac_model.predict_proba(scaled_vec[:, VIEW_SLICES["acoustic"]])[0][1])
        else:
            ac_prob_fake = float(fused_model.predict_proba(scaled_vec)[0][1])
            
        # Phonetic View: slice [830:1599] (HuBERT L6 + Co-Articulation)
        if "phonetic" in view_models:
            ph_model = view_models["phonetic"]
            ph_prob_fake = float(ph_model.predict_proba(scaled_vec[:, VIEW_SLICES["phonetic"]])[0][1])
        else:
            ph_prob_fake = ac_prob_fake
            
        # Semantic View: slice [1599:2367] (HuBERT L12 Context)
        if "semantic" in view_models:
            sem_model = view_models["semantic"]
            sem_prob_fake = float(sem_model.predict_proba(scaled_vec[:, VIEW_SLICES["semantic"]])[0][1])
        else:
            sem_prob_fake = ac_prob_fake
            
        # Raw Combined MLP Prediction
        raw_fused_fake = float(fused_model.predict_proba(scaled_vec)[0][1])

        # For uploaded/live call audio, channel variation can drive the phonetic
        # and semantic scores high on genuine speech. Weight the acoustic branch
        # more heavily for that input profile; benchmark demos keep the trained
        # fused-model score unchanged.
        cal_ph = ph_prob_fake
        cal_sem = sem_prob_fake
        if channel_robust:
            prob_fake = 0.70 * ac_prob_fake + 0.15 * ph_prob_fake + 0.15 * sem_prob_fake
            engine_mode = "Channel-robust weighted branches (acoustic 70%, phonetic 15%, semantic 15%)"
        else:
            prob_fake = raw_fused_fake
            engine_mode = "ASVspoof 2021 LA fused classifier"
        ac_prob_fake = float(np.clip(ac_prob_fake, 0.0, 1.0))
        ph_prob_fake = float(np.clip(cal_ph, 0.0, 1.0))
        sem_prob_fake = float(np.clip(cal_sem, 0.0, 1.0))
        prob_fake = float(np.clip(prob_fake, 0.0, 1.0))
        prob_real = float(1.0 - prob_fake)
        
    else:
        # No model means no class score. Use neutral placeholders for display;
        # the verdict below is explicitly unavailable.
        prob_fake = 0.5
        prob_real = 0.5
        ac_prob_fake = 0.5
        ph_prob_fake = 0.5
        sem_prob_fake = 0.5
        engine_mode = "Model bundle unavailable"

    # Use the primary fused model as the single source for the main decision.
    if bundle is None:
        verdict = "unavailable"
        verdict_text = "Model unavailable — no reliable result"
        verdict_sub = "The trained detector did not load, so no real/fake decision was produced."
    elif prob_fake >= 0.50:
        verdict = "fake"
        verdict_text = "FAKE"
        verdict_sub = "The selected model fake score is at or above 50%. This is a model prediction, not proof."
    else:
        verdict = "real"
        verdict_text = "REAL"
        verdict_sub = "The selected model fake score is below 50%. This is a model prediction, not proof of authenticity."

    is_deepfake = None if verdict == "unavailable" else verdict == "fake"
    confidence_pct = max(prob_fake, prob_real) * 100.0

    # Branch status badges matching the reference forensic cyber console
    def get_badge(prob):
        pct = int(round(prob * 100))
        if pct >= 75:
            return f"HIGH SCORE {pct}%", "#ef4444", "#450a0a"  # Red
        elif pct >= 50:
            return f"MID SCORE {pct}%", "#f59e0b", "#451a03"  # Amber
        else:
            return f"LOW SCORE {pct}%", "#2dd4bf", "#042f2e"   # Teal

    if verdict == "unavailable":
        ac_badge = ph_badge = sem_badge = "NO MODEL"
        ac_color = ph_color = sem_color = "#94a3b8"
        ac_bg = ph_bg = sem_bg = "#1e293b"
    else:
        ac_badge, ac_color, ac_bg = get_badge(ac_prob_fake)
        ph_badge, ph_color, ph_bg = get_badge(ph_prob_fake)
        sem_badge, sem_color, sem_bg = get_badge(sem_prob_fake)

    # Backward-compatible score field; the UI must not call it authenticity.
    authenticity_score_pct = round(prob_real * 100.0, 1)

    return {
        "is_deepfake": is_deepfake,
        "verdict": verdict,
        "prob_fake": prob_fake,
        "prob_real": prob_real,
        "prob_fake_pct": round(prob_fake * 100.0, 2),
        "prob_real_pct": round(prob_real * 100.0, 2),
        "confidence_pct": round(confidence_pct, 1),
        "authenticity_score_pct": authenticity_score_pct,
        "verdict_text": verdict_text,
        "verdict_sub": verdict_sub,
        "acoustic_branch": {
            "name": "Acoustic Branch (MFCC + Spectral + HuBERT L2)",
            "subtitle": "Voice synthesis detection — neural vocoder artifacts",
            "prob_fake": ac_prob_fake,
            "badge": ac_badge,
            "color": ac_color,
            "bg": ac_bg,
        },
        "phonetic_branch": {
            "name": "Phonetic Branch (HuBERT L6 + Co-Articulation)",
            "subtitle": "Playback attack / unnatural vocoder transition flux",
            "prob_fake": ph_prob_fake,
            "badge": ph_badge,
            "color": ph_color,
            "bg": ph_bg,
        },
        "semantic_branch": {
            "name": "Semantic Feature Branch (HuBERT L12 + Cosine)",
            "subtitle": "Temporal coherence & cross-view consistency verification",
            "prob_fake": sem_prob_fake,
            "badge": sem_badge,
            "color": sem_color,
            "bg": sem_bg,
        },
        "engine_mode": engine_mode
    }


def aggregate_window_inference(results):
    """Average model scores from multiple four-second windows and reclassify."""
    results = list(results)
    if not results:
        raise ValueError("At least one audio-window inference result is required.")
    if len(results) == 1:
        return results[0]

    combined = dict(results[0])
    prob_fake = float(np.mean([result["prob_fake"] for result in results]))
    prob_real = 1.0 - prob_fake
    if results[0]["verdict"] == "unavailable":
        verdict = "unavailable"
        verdict_text = "Model unavailable — no reliable result"
        verdict_sub = "The trained detector did not load, so no real/fake decision was produced."
    elif prob_fake >= 0.50:
        verdict = "fake"
        verdict_text = "FAKE"
        verdict_sub = f"The average fake score across {len(results)} four-second windows is at or above 50%. This is a model prediction, not proof."
    else:
        verdict = "real"
        verdict_text = "REAL"
        verdict_sub = f"The average fake score across {len(results)} four-second windows is below 50%. This is a model prediction, not proof of authenticity."

    combined.update({
        "verdict": verdict,
        "verdict_text": verdict_text,
        "verdict_sub": verdict_sub,
        "prob_fake": prob_fake,
        "prob_real": prob_real,
        "prob_fake_pct": round(prob_fake * 100.0, 2),
        "prob_real_pct": round(prob_real * 100.0, 2),
        "confidence_pct": round(max(prob_fake, prob_real) * 100.0, 2),
        "authenticity_score_pct": round(prob_real * 100.0, 2),
        "is_deepfake": None if verdict == "unavailable" else verdict == "fake",
        "engine_mode": f"{results[0]['engine_mode']} — averaged over {len(results)} windows",
    })

    for key in ("acoustic_branch", "phonetic_branch", "semantic_branch"):
        branch = dict(results[0][key])
        branch_prob = float(np.mean([result[key]["prob_fake"] for result in results]))
        pct = int(round(branch_prob * 100))
        if verdict == "unavailable":
            badge, color, bg = "NO MODEL", "#94a3b8", "#1e293b"
        elif pct >= 75:
            badge, color, bg = f"HIGH SCORE {pct}%", "#ef4444", "#450a0a"
        elif pct >= 50:
            badge, color, bg = f"MID SCORE {pct}%", "#f59e0b", "#451a03"
        else:
            badge, color, bg = f"LOW SCORE {pct}%", "#2dd4bf", "#042f2e"
        branch.update({"prob_fake": branch_prob, "badge": badge, "color": color, "bg": bg})
        combined[key] = branch

    return combined

