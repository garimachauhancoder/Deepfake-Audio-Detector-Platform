from pathlib import Path
from modules.preprocessing import load_and_preprocess_audio
from modules.features import load_hubert_models, extract_all_three_features
from modules.inference import load_model_bundle, run_multi_branch_inference

bundle, msg = load_model_bundle()
extractor, hubert, device = load_hubert_models()

files = [
    ('Dataset Real 1', 'test_samples/real_1.wav', 'BONAFIDE'),
    ('Dataset Real 2', 'test_samples/real_2.wav', 'BONAFIDE'),
    ('Dataset Real 3', 'test_samples/real_3.wav', 'BONAFIDE'),
    ('Demo Bonafide V-0912', 'demo_samples/case_v0912_bonafide.wav', 'BONAFIDE'),
    ('Uploaded WhatsApp Real', 'test_samples/WhatsApp Ptt 2026-11-15 at 19.41.53.ogg', 'BONAFIDE'),
    ('Dataset Fake 1', 'test_samples/fake_1.wav', 'DEEPFAKE'),
    ('Dataset Fake 2', 'test_samples/fake_2.wav', 'DEEPFAKE'),
    ('Dataset Fake 3', 'test_samples/fake_3.wav', 'DEEPFAKE'),
    ('Demo Deepfake V-0884', 'demo_samples/case_v0884_deepfake.wav', 'DEEPFAKE'),
]

print(f"{'Label':<25s} | {'Expected':<10s} | {'Verdict':<15s} | {'Prob Real':<10s} | {'Prob Fake':<10s} | {'Acoustic':<10s} | {'Phonetic':<10s} | {'Semantic':<10s} | {'Match?':<6s}")
print("=" * 125)

correct = 0
decided = 0
for label, path, expected in files:
    wav_4s, _, orig_sr, dur, _ = load_and_preprocess_audio(path)
    feat, forensic = extract_all_three_features(wav_4s, extractor, hubert, device, sr=16000)
    res = run_multi_branch_inference(feat, bundle)
    
    predicted = "UNAVAILABLE" if res["is_deepfake"] is None else ("DEEPFAKE" if res["is_deepfake"] else "BONAFIDE")
    match = "N/A" if predicted == "UNAVAILABLE" else ("PASS" if predicted == expected else "FAIL")
    if match == "PASS":
        correct += 1
    if match != "N/A":
        decided += 1
        
    verdict_display = predicted
    print(f"{label:<25s} | {expected:<10s} | {verdict_display:<15s} | {res['prob_real_pct']:5.1f}%     | {res['prob_fake_pct']:5.1f}%     | {res['acoustic_branch']['prob_fake']*100:5.1f}%     | {res['phonetic_branch']['prob_fake']*100:5.1f}%     | {res['semantic_branch']['prob_fake']*100:5.1f}%     | {match:<6s}")

print("=" * 125)
print(f"Accuracy on classified samples: {correct}/{decided} ({correct/decided*100:.1f}%)" if decided else "Accuracy unavailable: model produced no classifications")
