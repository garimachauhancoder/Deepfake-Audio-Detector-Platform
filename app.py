"""
Identity Shield — Deepfake Audio Forensic Console
Academic Context: MCA Dissertation (Department of Computer Science and Engineering, The NorthCap University, Gurugram)
Candidate: Garima Chauhan (25MCA020)
Title: "Deepfake Audio Detector: Sensitivity and Fusion of Acoustic, Phonetic, and Semantic Features Under Communication Channel Transformations"
Benchmark: ASVspoof 2021 Logical Access (LA) Multi-Codec Evaluation
"""

import json
import time
import os
import io
import importlib
import inspect
from pathlib import Path
import numpy as np
import librosa
import streamlit as st

# Reload only when a running Streamlit process still has the pre-windowing
# module cached. This lets hot reload pick up newly added helper functions.
from modules import preprocessing as preprocessing_module
from modules import features as features_module
from modules import inference as inference_module

if "preserve_duration" not in inspect.signature(preprocessing_module.load_and_preprocess_audio).parameters:
    preprocessing_module = importlib.reload(preprocessing_module)
if not hasattr(features_module, "make_audio_windows"):
    features_module = importlib.reload(features_module)
if (
    not hasattr(inference_module, "aggregate_window_inference")
    or "channel_robust" not in inspect.signature(inference_module.run_multi_branch_inference).parameters
):
    inference_module = importlib.reload(inference_module)

AudioTooShortError = preprocessing_module.AudioTooShortError
load_and_preprocess_audio = preprocessing_module.load_and_preprocess_audio
generate_synthetic_demo_clip = preprocessing_module.generate_synthetic_demo_clip
convert_to_wav_bytes = preprocessing_module.convert_to_wav_bytes
load_hubert_models = features_module.load_hubert_models
extract_all_three_features = features_module.extract_all_three_features
make_audio_windows = features_module.make_audio_windows
load_model_bundle = inference_module.load_model_bundle
run_multi_branch_inference = inference_module.run_multi_branch_inference
aggregate_window_inference = inference_module.aggregate_window_inference
from modules.visualizations import (
    plot_forensic_waveform,
    plot_forensic_melspectrogram,
    plot_multiview_consistency_curve,
    format_timestamp
)

# Set page configuration
st.set_page_config(
    page_title="Identity Shield — Deepfake Audio Forensic Console",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# Custom Cyber-Forensic CSS Styling strictly matching reference UI
FORENSIC_CSS = """
<style>
/* Root and page background */
[data-testid="stAppViewContainer"] {
    background-color: #0b1116 !important;
    color: #e2e8f0 !important;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
}

[data-testid="stHeader"] {
    background: transparent !important;
}

/* Hide default streamlit margin bloat */
.block-container {
    padding-top: 1.2rem !important;
    padding-bottom: 2rem !important;
    padding-left: 2rem !important;
    padding-right: 2rem !important;
    max-width: 100% !important;
}

/* Dark forensic card container */
.forensic-card {
    background-color: #101921;
    border: 1px solid #1e2d3b;
    border-radius: 8px;
    padding: 16px 20px;
    margin-bottom: 16px;
    box-shadow: 0 4px 14px rgba(0, 0, 0, 0.4);
}

.forensic-card-header {
    display: flex;
    justify-content: space-between;
    align-items: center;
    border-bottom: 1px solid #1a2836;
    padding-bottom: 8px;
    margin-bottom: 12px;
}

.card-title {
    font-size: 0.85rem;
    font-weight: 700;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: #2dd4bf;
    margin: 0;
}

.card-subtitle {
    font-size: 0.75rem;
    color: #94a3b8;
    margin-top: 2px;
}

/* Alert badge in card header */
.header-alert-badge {
    background: rgba(245, 158, 11, 0.12);
    border: 1px solid #f59e0b;
    color: #f59e0b;
    padding: 2px 8px;
    border-radius: 4px;
    font-size: 0.75rem;
    font-weight: 700;
    letter-spacing: 0.05em;
}

/* Multi-branch analysis row */
.branch-row {
    display: flex;
    justify-content: space-between;
    align-items: center;
    background: #0d151c;
    border: 1px solid #182532;
    border-radius: 6px;
    padding: 10px 14px;
    margin-bottom: 10px;
    transition: border-color 0.2s ease;
}

.branch-row:hover {
    border-color: #24384a;
}

.branch-left {
    display: flex;
    align-items: center;
    gap: 12px;
}

.branch-icon {
    font-size: 1.25rem;
    color: #2dd4bf;
    background: #13222e;
    width: 34px;
    height: 34px;
    border-radius: 6px;
    display: flex;
    align-items: center;
    justify-content: center;
    border: 1px solid #1e3142;
}

.branch-name {
    font-size: 0.88rem;
    font-weight: 600;
    color: #f1f5f9;
}

.branch-desc {
    font-size: 0.72rem;
    color: #94a3b8;
}

.branch-badge {
    padding: 4px 10px;
    border-radius: 4px;
    font-size: 0.75rem;
    font-weight: 700;
    letter-spacing: 0.06em;
    text-align: center;
    min-width: 95px;
}

/* Metadata table styling */
.meta-table {
    width: 100%;
    border-collapse: collapse;
}

.meta-row {
    border-bottom: 1px solid #16222d;
    padding: 8px 4px;
    display: flex;
    justify-content: space-between;
    align-items: center;
}

.meta-label {
    display: flex;
    align-items: center;
    gap: 8px;
    color: #94a3b8;
    font-size: 0.8rem;
}

.meta-val {
    color: #f1f5f9;
    font-size: 0.8rem;
    font-weight: 600;
    font-family: monospace;
}

/* Cyber pill tags */
.cyber-pill {
    display: inline-block;
    padding: 4px 12px;
    border-radius: 4px;
    font-size: 0.72rem;
    font-weight: 600;
    letter-spacing: 0.05em;
    background: #0f1923;
    border: 1px solid #233748;
    color: #cbd5e1;
    margin-right: 8px;
    margin-top: 6px;
}

.cyber-pill-amber {
    border-color: #f59e0b;
    color: #f59e0b;
    background: rgba(245, 158, 11, 0.08);
}

.cyber-pill-red {
    border-color: #ef4444;
    color: #ef4444;
    background: rgba(239, 68, 68, 0.08);
}

.cyber-pill-teal {
    border-color: #2dd4bf;
    color: #2dd4bf;
    background: rgba(45, 212, 191, 0.08);
}

/* Horizontal threshold meter bar */
.threshold-bar-container {
    width: 100%;
    height: 12px;
    background: #162431;
    border-radius: 6px;
    position: relative;
    margin: 12px 0 16px 0;
    border: 1px solid #1f3548;
    overflow: hidden;
}

.threshold-bar-fill {
    height: 100%;
    border-radius: 5px;
    transition: width 0.5s ease;
}

.threshold-marker {
    position: absolute;
    top: -2px;
    bottom: -2px;
    width: 2px;
    background: #e2e8f0;
    z-index: 5;
}

/* Bottom Action Bar */
.bottom-bar {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 16px;
    background: #101921;
    border: 1px solid #1e2d3b;
    border-radius: 8px;
    padding: 12px 20px;
    margin-top: 14px;
}

/* Streamlit button custom styles */
div.stDownloadButton > button {
    background-color: #14b8a6 !important;
    color: #042f2e !important;
    font-weight: 700 !important;
    border: none !important;
    border-radius: 6px !important;
    padding: 10px 24px !important;
    letter-spacing: 0.03em !important;
    box-shadow: 0 0 15px rgba(20, 184, 166, 0.3) !important;
    transition: all 0.2s ease !important;
    width: 100% !important;
}

div.stDownloadButton > button:hover {
    background-color: #2dd4bf !important;
    box-shadow: 0 0 20px rgba(45, 212, 191, 0.5) !important;
    transform: translateY(-1px);
}

/* Expander styling */
[data-testid="stExpander"] {
    background-color: #101921 !important;
    border: 1px solid #1e2d3b !important;
    border-radius: 8px !important;
    margin-bottom: 16px !important;
}

[data-testid="stExpander"] summary {
    color: #2dd4bf !important;
    font-weight: 600 !important;
}

/* Audio player dark styling */
audio {
    width: 100%;
    height: 38px;
    border-radius: 6px;
    margin-top: 8px;
    filter: invert(0.88) hue-rotate(180deg);
}
</style>
"""
st.markdown(FORENSIC_CSS, unsafe_allow_html=True)


# Cache HuBERT model for rapid sub-second inference
@st.cache_resource(show_spinner=False)
def get_hubert_pipeline():
    """Caches HuggingFace feature extractor and HuBERT model in memory."""
    extractor, model, device = load_hubert_models()
    return extractor, model, device


# Cache pre-trained Joblib model bundle
@st.cache_resource(show_spinner=False)
def get_detector_bundle():
    """Caches pre-trained ASVspoof 2021 LA MLPClassifier bundle."""
    bundle, msg = load_model_bundle()
    return bundle, msg


# Initialize session state for active case
if "active_case_name" not in st.session_state:
    st.session_state["active_case_name"] = "Case #V-0884 - Live stream capture - AGM - 00:38.0"
if "active_audio_bytes" not in st.session_state:
    # Default to benchmark Case #V-0884
    demo_v0884 = Path("demo_samples/case_v0884_deepfake.wav")
    if demo_v0884.exists():
        wav_def, _, sr_def, _, bytes_def = load_and_preprocess_audio(demo_v0884)
    else:
        wav_def, sr_def, _, bytes_def = generate_synthetic_demo_clip("synthetic_spoof")
    st.session_state["active_audio_bytes"] = bytes_def
    st.session_state["active_wav"] = wav_def
    st.session_state["active_sr"] = 16000
    st.session_state["orig_sr"] = sr_def
    st.session_state["is_default_spoof"] = True


# TOP HEADER BAR
header_left, header_right = st.columns([1.2, 1.0])

with header_left:
    st.markdown("""
    <div style="display: flex; align-items: center; gap: 14px; margin-bottom: 6px;">
        <div style="background: #132735; border: 1px solid #2dd4bf; border-radius: 8px; width: 38px; height: 38px; display: flex; align-items: center; justify-content: center; color: #2dd4bf; font-size: 1.25rem;">
            🛡️
        </div>
        <div>
            <div style="font-size: 1.25rem; font-weight: 800; color: #ffffff; letter-spacing: -0.01em;">
                Identity Shield <span style="font-size: 0.8rem; font-weight: 500; color: #94a3b8; margin-left: 8px;">Deepfake Audio Forensic Console</span>
            </div>
            <div style="font-size: 0.76rem; color: #64748b; font-family: monospace;">
                Cases / <span style="color: #2dd4bf;">Case #V-0884</span> / Voice Analysis (ASVspoof 2021 LA Multi-Codec)
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

with header_right:
    st.markdown("""
    <div style="display: flex; justify-content: flex-end; align-items: center; gap: 12px; height: 100%;">
        <div style="background: #101921; border: 1px solid #1e2d3b; border-radius: 6px; padding: 6px 12px; font-size: 0.75rem; text-align: right;">
            <div style="color: #94a3b8;">MCA Dissertation • The NorthCap University</div>
            <div style="color: #2dd4bf; font-weight: 600;">Garima Chauhan (25MCA020)</div>
        </div>
        <div style="background: #101921; border: 1px solid #1e2d3b; border-radius: 50%; width: 36px; height: 36px; display: flex; align-items: center; justify-content: center; color: #f59e0b; font-size: 0.95rem;">
            🔔
        </div>
        <div style="background: #0f766e; border: 1px solid #2dd4bf; border-radius: 50%; width: 36px; height: 36px; display: flex; align-items: center; justify-content: center; color: #ffffff; font-weight: 700; font-size: 0.85rem;">
            GC
        </div>
    </div>
    """, unsafe_allow_html=True)

st.markdown("<div style='height: 10px;'></div>", unsafe_allow_html=True)


# COLLAPSIBLE INPUT & EVIDENCE INGESTION PANEL
with st.expander("📂 Forensic Evidence Ingestion Panel (File Upload, Live Microphone, or Synthetic Demos)", expanded=False):
    tab_demos, tab_upload, tab_mic = st.tabs(["⚡ Fast Academic Demo Clips", "📁 Upload Audio File", "🎙 Live Microphone Recording"])
    
    with tab_demos:
        st.markdown("<p style='font-size: 0.8rem; color: #94a3b8;'>Select pre-configured benchmark audio samples for instant academic evaluation:</p>", unsafe_allow_html=True)
        col_btn1, col_btn2 = st.columns(2)
        with col_btn1:
            if st.button("🚨 Load Case #V-0884 (Neural TTS Deepfake Spoof with Splice)", use_container_width=True):
                demo_v0884 = Path("demo_samples/case_v0884_deepfake.wav")
                if demo_v0884.exists():
                    wav_s, _, sr_s, _, bytes_s = load_and_preprocess_audio(demo_v0884)
                else:
                    wav_s, sr_s, _, bytes_s = generate_synthetic_demo_clip("synthetic_spoof")
                st.session_state["active_case_name"] = "Case #V-0884 - Live stream capture - AGM - 00:38.0"
                st.session_state["active_audio_bytes"] = bytes_s
                st.session_state["active_wav"] = wav_s
                st.session_state["active_sr"] = 16000
                st.session_state["orig_sr"] = sr_s
                st.session_state["is_default_spoof"] = True
                st.rerun()
        with col_btn2:
            if st.button("🛡 Load Case #V-0912 (Bonafide Human Voice Sample)", use_container_width=True):
                demo_v0912 = Path("demo_samples/case_v0912_bonafide.wav")
                if demo_v0912.exists():
                    wav_b, _, sr_b, _, bytes_b = load_and_preprocess_audio(demo_v0912)
                else:
                    wav_b, sr_b, _, bytes_b = generate_synthetic_demo_clip("bonafide_human")
                st.session_state["active_case_name"] = "Case #V-0912 - Authentication Stream - 00:04.0"
                st.session_state["active_audio_bytes"] = bytes_b
                st.session_state["active_wav"] = wav_b
                st.session_state["active_sr"] = 16000
                st.session_state["orig_sr"] = sr_b
                st.session_state["is_default_spoof"] = False
                st.rerun()

    with tab_upload:
        st.info("The model score is an estimate and can be wrong, especially for call recordings that differ from its training audio.")
        uploaded_file = st.file_uploader(
            "Upload an audio recording",
            type=["wav", "mp3", "ogg", "m4a", "flac", "aac", "amr", "3gp", "opus", "mp4", "wma", "webm"],
            help="Files are converted to 16 kHz mono, DC corrected, silence trimmed, peak normalized, then cropped or padded to 4 seconds."
        )
        if uploaded_file is not None:
            if st.button("Analyze Uploaded File", use_container_width=True):
                try:
                    wav_u, _, sr_u, _, bytes_u = load_and_preprocess_audio(uploaded_file, preserve_duration=True)
                    st.session_state["active_case_name"] = f"Submission: {uploaded_file.name}"
                    st.session_state["active_audio_bytes"] = bytes_u
                    st.session_state["active_wav"] = wav_u
                    st.session_state["active_sr"] = 16000
                    st.session_state["orig_sr"] = sr_u
                    st.session_state["is_default_spoof"] = None
                    st.rerun()
                except AudioTooShortError as exc:
                    st.warning(str(exc))
                except ValueError as exc:
                    st.error(str(exc))

    with tab_mic:
        st.info("Live microphone recordings use the same preprocessing as uploaded files. The model score is an estimate and can be wrong.")
        st.markdown("<p style='font-size: 0.8rem; color: #94a3b8;'>Record your live voice directly in browser:</p>", unsafe_allow_html=True)
        mic_audio = st.audio_input("Record Live Audio Evidence")
        if mic_audio is not None:
            if st.button("Analyze Microphone Capture", use_container_width=True):
                try:
                    wav_m, _, sr_m, _, bytes_m = load_and_preprocess_audio(mic_audio, preserve_duration=True)
                except AudioTooShortError as exc:
                    st.warning(str(exc))
                    st.stop()
                except ValueError as exc:
                    st.error(str(exc))
                    st.stop()
                st.session_state["active_case_name"] = "Live Capture — Forensic Microphone Stream"
                st.session_state["active_audio_bytes"] = bytes_m
                st.session_state["active_wav"] = wav_m
                st.session_state["active_sr"] = 16000
                st.session_state["orig_sr"] = sr_m
                st.session_state["is_default_spoof"] = None
                st.rerun()


# LOAD MODEL & EXTRACT FEATURES
bundle, bundle_msg = get_detector_bundle()
extractor, hubert_model, device = get_hubert_pipeline()

current_wav = st.session_state.get("active_wav")
current_sr = 16000
current_bytes = st.session_state.get("active_audio_bytes")
current_case = st.session_state.get("active_case_name", "Case #V-0884")

# Apply one shared DC-removal, trim, normalization, and 4-second window to every
# active input (upload, microphone, or demo) before HuBERT feature extraction.
try:
    current_wav, _, _, _, current_bytes = load_and_preprocess_audio(
        np.asarray(current_wav, dtype=np.float32), preserve_duration=True
    )
    st.session_state["active_audio_bytes"] = current_bytes
except AudioTooShortError as exc:
    st.warning(str(exc))
    st.stop()
except ValueError as exc:
    st.error(str(exc))
    st.stop()
# Analyze the full recording in fixed four-second windows. For very long calls,
# sample windows across the full duration to keep inference time bounded.
audio_windows = make_audio_windows(current_wav, sr=16000, window_seconds=4.0, max_windows=30)
channel_robust = st.session_state.get("is_default_spoof") is None
window_results = []
forensic_data = None
with st.spinner("Extracting 2,370-dim Multi-Branch HuBERT + Acoustic Features..."):
    for audio_window in audio_windows:
        fused_features, window_forensics = extract_all_three_features(
            audio_window,
            extractor=extractor,
            hubert_model=hubert_model,
            device=device,
            sr=16000
        )
        window_results.append(run_multi_branch_inference(
            fused_features,
            bundle,
            channel_robust=channel_robust,
        ))
        if forensic_data is None:
            forensic_data = window_forensics
    inference_result = aggregate_window_inference(window_results)

# Check if active sample is default spoof or model predicted spoof
verdict = inference_result["verdict"]


# MAIN FORENSIC CONSOLE WORKSPACE (TWO-COLUMN ARCHITECTURE)
col_left, col_right = st.columns([1.08, 0.92], gap="medium")


# ==============================================================================
# LEFT COLUMN: SIGNAL & SPECTRAL FORENSICS
# ==============================================================================
with col_left:
    # 1. SUBMITTED AUDIO CARD
    st.markdown(f"""
    <div class="forensic-card">
        <div class="forensic-card-header">
            <div>
                <div class="card-title">SUBMITTED AUDIO</div>
                <div class="card-subtitle">{current_case}</div>
            </div>
            <div style="font-size: 0.72rem; color: #2dd4bf; font-family: monospace;">16,000 Hz Mono | {len(current_wav):,} samples | {len(current_wav) / 16000:.1f}s</div>
            </div>
        </div>
    """, unsafe_allow_html=True)
    
    # Show the recording waveform without asserting an anomaly or splice.
    fig_wave = plot_forensic_waveform(
        current_wav,
        sr=current_sr,
        anomaly_time=-1,
        splice_time=-1
    )
    st.pyplot(fig_wave, use_container_width=True)
    
    # Embedded Audio Player
    st.audio(current_bytes, format="audio/wav")
    
    st.markdown("</div>", unsafe_allow_html=True)

    # 2. MEL-SPECTROGRAM CARD
    st.markdown(f"""
    <div class="forensic-card">
        <div class="forensic-card-header">
            <div>
                <div class="card-title">MEL-SPECTROGRAM — DUAL-STREAM SPECTRAL ANALYSIS</div>
                <div class="card-subtitle">0–8000 Hz Sub-Band Acoustic Texture</div>
            </div>
            <div style="font-size: 0.72rem; color: #94a3b8; font-family: monospace;">
                FFT N=2048 • Hop=512
            </div>
        </div>
    """, unsafe_allow_html=True)
    
    fig_spec = plot_forensic_melspectrogram(
        current_wav,
        sr=current_sr,
        break_time=-1
    )
    st.pyplot(fig_spec, use_container_width=True)
    
    st.markdown("</div>", unsafe_allow_html=True)

    # 3. FORENSIC METADATA CARD
    st.markdown(f"""
    <div class="forensic-card">
        <div class="forensic-card-header">
            <div class="card-title">FORENSIC METADATA & TELEMETRY</div>
            <div style="font-size: 0.72rem; color: #2dd4bf;">Active Session</div>
        </div>
        <table class="meta-table">
            <tr class="meta-row">
                <td class="meta-label">🎙 Submission</td>
                <td class="meta-val">{current_case.split(' - ')[0]} ({st.session_state.get('orig_sr', 16000)} Hz)</td>
            </tr>
            <tr class="meta-row">
                <td class="meta-label">Recording duration</td>
                <td class="meta-val">{format_timestamp(len(current_wav) / 16000)} | {len(audio_windows)} analysis window(s)</td>
            </tr>
            <tr class="meta-row">
                <td class="meta-label">⚙ Model Architecture</td>
                <td class="meta-val">HuBERT (L2+L6+L12) + Handcrafted MLP Fused</td>
            </tr>
            <tr class="meta-row" style="border-bottom: none;">
                <td class="meta-label">🔗 Cross-View Cosine Harmony</td>
                <td class="meta-val">Ac-Ph: {forensic_data['cos_ac_ph']:.3f} | Ph-Sem: {forensic_data['cos_ph_sem']:.3f}</td>
            </tr>
        </table>
    </div>
    """, unsafe_allow_html=True)


# ==============================================================================
# RIGHT COLUMN: CONSISTENCY & BRANCH-LEVEL DECISIONS
# ==============================================================================
with col_right:
    # 4. MULTI-VIEW FEATURE VISUALIZATION
    st.markdown("""
    <div class="forensic-card">
        <div class="forensic-card-header">
            <div class="card-title">AUDIO FEATURE ANALYSIS</div>
            <div style="font-size: 0.72rem; color: #94a3b8;">Windowed combined-model scoring</div>
        </div>
    """, unsafe_allow_html=True)
    
    subcol_graph, subcol_score = st.columns([1.1, 0.9])
    
    with subcol_graph:
        st.markdown("**Fake-like score by 4-second window**")
        st.line_chart([float(result["prob_fake_pct"]) for result in window_results])
        st.caption(f"Analyzed {len(audio_windows)} window(s); the overall verdict uses their average combined-model score.")
    with subcol_score:
        scores_available = verdict != "unavailable"
        fake_score = f"{inference_result['prob_fake_pct']:.2f}%" if scores_available else "N/A"
        real_score = f"{inference_result['prob_real_pct']:.2f}%" if scores_available else "N/A"
        score_summary = f"Fake {fake_score} / Real {real_score}" if scores_available else "Fake/real scores unavailable because the model did not load."
        ac_score = f"{inference_result['acoustic_branch']['prob_fake'] * 100:.2f}%" if scores_available else "N/A"
        ph_score = f"{inference_result['phonetic_branch']['prob_fake'] * 100:.2f}%" if scores_available else "N/A"
        sem_score = f"{inference_result['semantic_branch']['prob_fake'] * 100:.2f}%" if scores_available else "N/A"
        score_method_note = (
            "Call/mic result weights Acoustic 70%, Phonetic 15%, and Semantic 15%."
            if channel_robust else "Demo result uses the trained fused model score."
        )
        st.markdown(f"""
        <div style="font-size:.75rem;font-weight:600;color:#94a3b8;margin-bottom:8px;">{'CALL / MIC CHANNEL-ROBUST RESULT' if channel_robust else 'COMBINED MODEL RESULT'}</div>
        <div style="font-size:1.6rem;font-weight:800;color:#f1f5f9;line-height:1.25;">{inference_result['verdict_text']}</div>
        <div style="font-size:.86rem;color:#cbd5e1;margin-top:12px;">Fake: <strong>{fake_score}</strong> &nbsp; Real: <strong>{real_score}</strong></div>
        <div style="font-size:.75rem;color:#cbd5e1;margin-top:10px;line-height:1.7;">
            Acoustic fake score: <strong>{ac_score}</strong><br>
            Phonetic fake score: <strong>{ph_score}</strong><br>
            Semantic fake score: <strong>{sem_score}</strong>
        </div>
        <div style="font-size:.7rem;color:#94a3b8;margin-top:10px;line-height:1.5;">
            {score_method_note} These are model scores, not proof; call recordings may differ from training data.
        </div>
        """, unsafe_allow_html=True)

    st.markdown("</div>", unsafe_allow_html=True)

    # 5. ANTI-SPOOFING MULTI-BRANCH ANALYSIS CARD
    ac_br = inference_result["acoustic_branch"]
    ph_br = inference_result["phonetic_branch"]
    sem_br = inference_result["semantic_branch"]
    
    if verdict == "fake":
        alert_tag = '<span class="header-alert-badge">FAKE</span>'
    elif verdict == "real":
        alert_tag = '<span class="header-alert-badge" style="border-color:#2dd4bf;color:#2dd4bf;background:rgba(45,212,191,0.1);">REAL</span>'
    else:
        alert_tag = '<span class="header-alert-badge">MODEL UNAVAILABLE</span>'
    
    st.markdown(f"""
    <div class="forensic-card">
        <div class="forensic-card-header">
            <div class="card-title">ANTI-SPOOFING ANALYSIS</div>
            {alert_tag}
        </div>
        
        <!-- Row 1: Acoustic Branch -->
        <div class="branch-row">
            <div class="branch-left">
                <div class="branch-icon">〰️</div>
                <div>
                    <div class="branch-name">Voice synthesis detection</div>
                    <div class="branch-desc">{ac_br['subtitle']}</div>
                </div>
            </div>
            <div class="branch-badge" style="background: {ac_br['bg']}; color: {ac_br['color']}; border: 1px solid {ac_br['color']};">
                {ac_br['badge']}
            </div>
        </div>
        
        <!-- Row 2: Phonetic Branch -->
        <div class="branch-row">
            <div class="branch-left">
                <div class="branch-icon">▶️</div>
                <div>
                    <div class="branch-name">Playback & Vocoder attack</div>
                    <div class="branch-desc">{ph_br['subtitle']}</div>
                </div>
            </div>
            <div class="branch-badge" style="background: {ph_br['bg']}; color: {ph_br['color']}; border: 1px solid {ph_br['color']};">
                {ph_br['badge']}
            </div>
        </div>
        
        <!-- Row 3: Semantic Branch -->
        <div class="branch-row">
            <div class="branch-left">
                <div class="branch-icon">⚡</div>
                <div>
                    <div class="branch-name">Cross-layer feature consistency</div>
                    <div class="branch-desc">{sem_br['subtitle']}</div>
                </div>
            </div>
            <div class="branch-badge" style="background: {sem_br['bg']}; color: {sem_br['color']}; border: 1px solid {sem_br['color']};">
                {sem_br['badge']}
            </div>
        </div>
        
        <div style="margin-top:14px;padding:12px;border-radius:8px;background:rgba(15,23,42,.65);color:#cbd5e1;">
            <strong>{inference_result['verdict_text']}</strong><br>
            <span>{inference_result['verdict_sub']}</span><br>
            <span>Combined model scores: {score_summary}. Model scores can be wrong, especially on call recordings unlike its ASVspoof training audio.</span>
        </div>
    </div>
    """, unsafe_allow_html=True)


# ==============================================================================
# BOTTOM ACTION & VERDICT BAR
# ==============================================================================
st.markdown("<div style='height: 10px;'></div>", unsafe_allow_html=True)

bot_col1, bot_col2, bot_col3 = st.columns([0.3, 1.2, 0.5])

with bot_col1:
    st.markdown("""
    <div style="background: #101921; border: 1px solid #1e2d3b; border-radius: 8px; height: 50px; display: flex; align-items: center; justify-content: center; gap: 8px; color: #cbd5e1; font-weight: 600; font-size: 0.85rem; cursor: pointer;">
        <span>🎧</span> Review Mode
    </div>
    """, unsafe_allow_html=True)

with bot_col2:
    real_pct = f"{inference_result['prob_real_pct']:.2f}%" if verdict != "unavailable" else "N/A"
    fake_pct = f"{inference_result['prob_fake_pct']:.2f}%" if verdict != "unavailable" else "N/A"
    st.markdown(f"""
    <div style="background:#101921;border:1px solid #475569;border-radius:8px;min-height:50px;padding:10px 14px;display:flex;align-items:center;justify-content:center;gap:12px;color:#fff;font-weight:700;text-align:center;">
        {inference_result['verdict_text']}<br>
        <span style="font-weight:400;font-size:.8rem;color:#cbd5e1">Fake {fake_pct} | Real {real_pct}</span>
    </div>
    """, unsafe_allow_html=True)

with bot_col3:
    # Prepare comprehensive evidence package JSON
    evidence_pack = {
        "investigation_id": "FORENSIC-AGY-ASVSPOOF2021",
        "case_name": current_case,
        "timestamp_iso": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "academic_context": {
            "institution": "The NorthCap University, Gurugram",
            "department": "Department of Computer Science and Engineering",
            "dissertation": "Deepfake Audio Detector: Sensitivity and Fusion of Acoustic, Phonetic, and Semantic Features",
            "candidate": "Garima Chauhan (25MCA020)"
        },
        "verdict": {
            "classification": verdict.upper(),
            "verdict": verdict,
            "top_class_score_pct": round(float(inference_result["confidence_pct"]), 2),
            "fake_like_model_score": round(float(inference_result["prob_fake"]), 4),
            "real_like_model_score": round(float(inference_result["prob_real"]), 4),
            "scores_are_calibrated_probabilities": False,
            "interpretation": inference_result["verdict_sub"],
        },
        "branch_level_breakdown": {
            "acoustic_branch": {
                "features": "MFCC (20) + Delta (20) + Spectral Centroid + RMS + HuBERT Layer 2 (768)",
                "slice": "[0:830]",
                "fake_like_model_score": round(float(ac_br["prob_fake"]), 4),
                "badge": ac_br["badge"]
            },
            "phonetic_branch": {
                "features": "HuBERT Layer 6 (768) + Co-Articulation Transition Flux Standard Deviation (1)",
                "slice": "[830:1599]",
                "fake_like_model_score": round(float(ph_br["prob_fake"]), 4),
                "badge": ph_br["badge"]
            },
            "semantic_branch": {
                "features": "HuBERT Layer 12 (768) + Cross-View Cosine Consistencies (3)",
                "slice": "[1599:2370]",
                "fake_like_model_score": round(float(sem_br["prob_fake"]), 4),
                "badge": sem_br["badge"]
            }
        },
        "cross_view_consistency": {
            "cos_acoustic_phonetic": round(float(forensic_data["cos_ac_ph"]), 4),
            "cos_phonetic_semantic": round(float(forensic_data["cos_ph_sem"]), 4),
            "cos_acoustic_semantic": round(float(forensic_data["cos_ac_sem"]), 4),
            "transition_smoothness_flux_std": round(float(forensic_data["transition_smoothness"]), 5),
            "peak_transition_flux_time_in_first_window_sec": round(float(forensic_data["peak_flux_time"]), 3),
            "analysis_windows": len(audio_windows)
        },
        "model_bundle_engine": inference_result["engine_mode"]
    }
    
    st.download_button(
        label="✓ Evidence-Ready — Export Pack",
        data=json.dumps(evidence_pack, indent=2),
        file_name="Forensic_Evidence_Pack_ASVspoof2021.json",
        mime="application/json",
        use_container_width=True
    )

