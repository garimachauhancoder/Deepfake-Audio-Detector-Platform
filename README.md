# Identity Shield: Deepfake Audio Detection Platform

An academic Streamlit application for screening speech recordings for audio patterns associated with synthetic or manipulated speech.

## Project context

- **Dissertation:** Deepfake Audio Detector: Sensitivity and Fusion of Acoustic, Phonetic, and Semantic Features Under Communication Channel Transformations
- **Department:** Computer Science and Engineering, The NorthCap University, Gurugram
- **Benchmark model:** ASVspoof 2021 Logical Access (LA)
- **Model:** HuBERT-derived features and a saved scikit-learn MLP classifier

## What the result means

The result is a **model prediction**, not proof that a recording is real or fake. The saved model was trained on ASVspoof 2021 LA audio. WhatsApp, phone-call, compressed, and live microphone recordings can differ from that training data and can still be misclassified. The channel-aware weighting described below is a heuristic and has not been calibrated against a labeled call-recording dataset.

The app does not verify a speaker's identity. Waveform, spectrogram, and feature plots are visual aids; they do not confirm a splice, speaker match, or authenticity.

## Supported audio inputs

The upload control accepts:

`wav`, `mp3`, `ogg`, `m4a`, `flac`, `aac`, `amr`, `3gp`, `opus`, `mp4`, `wma`, and `webm`.

The app first tries SoundFile. If SoundFile cannot decode a file, it uses the FFmpeg binary supplied by `imageio-ffmpeg`. For MP4 and 3GP containers, the first audio stream is selected and video is discarded. Install dependencies from `requirements.txt` to enable this fallback.

## Audio preprocessing

Uploads and browser microphone recordings use the same preprocessing path:

1. Decode and resample to **16,000 Hz**, mono, `float32`.
2. Remove DC offset by subtracting the waveform mean.
3. Trim leading and trailing silence with `librosa.effects.trim(top_db=25)`.
4. Peak-normalize when the peak amplitude exceeds `1e-6`.
5. Reject silent or trimmed audio shorter than **0.5 seconds** with: `Recording too short or silent - please speak for 2-4 seconds.`
6. Keep the full normalized recording for analysis. The app does not discard everything after the first four seconds.

The model was trained using four-second inputs. The app creates four-second windows from longer recordings, ignores windows with very little signal activity, and analyzes up to 30 windows sampled across the recording. A final overlapping window may be included to cover a useful tail. It averages window scores for the displayed result. Shorter recordings are zero-padded to one four-second input after the minimum-duration check.

## Features and scoring

Each four-second window produces a 2,370-dimensional feature vector:

- **Acoustic:** 62 handcrafted spectral/MFCC features plus 768 HuBERT Layer 2 features (830 total).
- **Phonetic:** 768 HuBERT Layer 6 features plus one transition-flux feature (769 total).
- **Semantic:** 768 HuBERT Layer 12 features.
- **Cross-view consistency:** Three pairwise cosine similarities.

The UI shows Fake and Real scores and the Acoustic, Phonetic, and Semantic fake scores. These classifier scores are not guaranteed probabilities of authenticity.

### Demo clips

Academic demo clips use the saved combined classifier's `prob_fake` score:

- `prob_fake >= 0.50` -> **FAKE**
- `prob_fake < 0.50` -> **REAL**

### Uploaded and live recordings

Uploads and microphone recordings use this channel-aware weighted score for each window:

```text
fake score = 0.70 * acoustic fake score
           + 0.15 * phonetic fake score
           + 0.15 * semantic fake score
```

The app averages those window-level scores and applies the same 50% decision threshold. Acoustic features receive more weight because call codecs and recording channels can shift phonetic and semantic scores. This may reduce some false alarms, but it can also miss fakes. The weights have not been validated on a representative labeled call-recording dataset.

## Run the app on Windows

The saved model was serialized with **scikit-learn 1.6.1**. Keep that version when loading the model; `requirements.txt` pins it.

### Create or rebuild the virtual environment

If `.venv` is missing or a package installation left it incomplete, close the running Streamlit app and rebuild the environment. In PowerShell, from the project directory:

```powershell
Remove-Item -Recurse -Force .venv
uv venv .venv --python 3.12
uv pip install --python .venv\Scripts\python.exe -r requirements.txt
```

Alternatively, use `python -m venv .venv`, activate `.venv\Scripts\Activate.ps1`, then run `python -m pip install -r requirements.txt`.

Launch with either:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

or:

```powershell
.\run_app.ps1
```

The batch launcher is also available as `run_app.bat`. Streamlit serves the app at `http://localhost:8501` by default.

The first run may need network access to download `facebook/hubert-base-ls960` from Hugging Face. The app also needs the saved detector bundle, normally at:

```text
models/deepfake_detector_asvspoof2021.pkl
```

The loader checks a few alternate project-relative locations. If the bundle is missing or invalid, the app reports that no model result is available; the heuristic fallback is not treated as a real/fake prediction.

## Using the app

1. Open **Upload Audio File** or **Live Microphone Recording**.
2. Upload a supported recording or record a short voice sample.
3. Select **Analyze Uploaded File** or **Analyze Microphone Capture**.
4. Read the main Fake/Real score, the three branch scores, and the number of analysis windows.
5. Use **Fast Academic Demo Clips** to inspect the benchmark demonstrations.

The exported JSON evidence package includes the verdict, scores, scoring mode, branch breakdown, and feature metadata.

## Repository layout

```text
app.py                    Streamlit user interface and analysis workflow
modules/preprocessing.py  Audio decoding, FFmpeg fallback, and normalization
modules/features.py       HuBERT feature extraction and full-recording windowing
modules/inference.py      Fused and channel-aware scoring and verdict logic
modules/visualizations.py Waveform, spectrogram, and feature plots
models/                   Saved detector model bundle
demo_samples/             Bundled academic demonstration recordings
test_samples/             Verification recordings, including a WhatsApp OGG sample
notebooks/                Model training and benchmark analysis
requirements.txt           Dependencies and model-compatible scikit-learn pin
run_app.ps1                PowerShell launcher
run_app.bat                Windows batch launcher
```

## Verification utility

`verify_platform.py` runs the saved model over its listed local samples and prints each expected label beside the model result. It is a diagnostic, not a guarantee of performance on new call-recording sources. Run it from the project directory after installing dependencies:

```powershell
.\.venv\Scripts\python.exe verify_platform.py
```

## Troubleshooting

- **Unsupported audio or decode error:** Confirm the file has an audio track and install dependencies so `imageio-ffmpeg` is available. MP4/3GP video is ignored; the first audio stream is decoded.
- **Short or silent recording warning:** Record speech for 2-4 seconds with a clear signal.
- **No model result:** Confirm the detector bundle exists under `models/` and can be loaded.
- **Model load or scikit-learn warning:** Rebuild the virtual environment using the pinned `scikit-learn==1.6.1` dependency. Do not update scikit-learn independently while this saved model is in use.
- **Old helper import after code changes:** Refresh the Streamlit page. The app reloads stale cached feature/inference modules when newer helpers are required; if it still fails, stop and relaunch Streamlit.
- **Unexpected call or microphone classification:** Compare the three branch scores and remember the call/mic weighting is a heuristic. Reliable performance for these sources requires labeled real and synthetic call recordings, followed by calibration and evaluation on separate recordings.