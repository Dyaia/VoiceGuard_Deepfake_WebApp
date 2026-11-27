"""
Audio Deepfake Detector — Flask Backend
Models trained in: speech-recognition-models.ipynb
Features: MFCC(20) + Delta(20) + Delta²(20) + Chroma(12) + SpectralContrast(7) + RMS(1) = 80
Input shape: (80, 250) for CNN+BiLSTM  |  (80, 250, 1) for ResNet
"""

import os
import io
import traceback
import numpy as np
import librosa
import tensorflow as tf
from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
from werkzeug.utils import secure_filename
from werkzeug.exceptions import HTTPException, RequestEntityTooLarge


app = Flask(__name__)
CORS(app)
app.config['MAX_CONTENT_LENGTH'] = 50 * 1024 * 1024  # 50 MB
BASE_DIR = os.path.dirname(os.path.abspath(__file__))


ALLOWED_EXTENSIONS = {'wav', 'mp3', 'flac', 'ogg', 'm4a', 'webm'}


# ─── Global error handlers — always return JSON ───────────────────────────────
@app.errorhandler(Exception)
def handle_exception(e):
    if isinstance(e, HTTPException):
        return jsonify({'error': f'HTTP {e.code}: {e.description}'}), e.code
    if isinstance(e, RequestEntityTooLarge):
        return jsonify({'error': 'File too large (max 50 MB)'}), 413
    tb = traceback.format_exc()
    print("=== UNHANDLED EXCEPTION ===")
    print(tb)
    return jsonify({'error': str(e), 'detail': tb.splitlines()[-1]}), 500


@app.errorhandler(413)
def too_large(e):
    return jsonify({'error': 'File too large (max 50 MB)'}), 413


# ─── Model registry ───────────────────────────────────────────────────────────
MODELS = {
    'cnn_bilstm': {
        'name':        'CNN + BiLSTM',
        'file':        'audio_deepfake_cnn_bilstm_new.keras',
        'description': 'Sequential CNN with 3 Conv2D blocks + Bidirectional LSTM layers',
        'instance':    None,
    },
    'resnet': {
        'name':        'ResNet V3',
        'file':        'best_model_resnet.keras',
        'description': 'Deep residual network with skip connections (ResNet_AudioDeepfake_V3)',
        'instance':    None,
    },
}


def get_model_path(entry: dict) -> str:
    return os.path.join(BASE_DIR, entry['file'])


# ─── Model loader ─────────────────────────────────────────────────────────────
def load_or_get_model(model_key: str):
    entry = MODELS[model_key]
    if entry['instance'] is not None:
        return entry['instance'], None

    path = get_model_path(entry)
    print(f"[load_model] Looking for: {path}")

    if not os.path.exists(path):
        msg = (f"Model file not found: '{entry['file']}'. "
               f"Place it in: {BASE_DIR}")
        print(f"[load_model] ERROR — {msg}")
        return None, msg

    try:
        print(f"[load_model] Loading {entry['name']} ...")
        entry['instance'] = tf.keras.models.load_model(path)
        expected = entry['instance'].input_shape
        # ✅ Log the actual shape — no hard assertion, models may differ
        print(f"[load_model] OK — input shape: {expected}")
        return entry['instance'], None
    except Exception as e:
        tb = traceback.format_exc()
        print(f"[load_model] FAILED:\n{tb}")
        return None, f"Failed to load '{entry['name']}': {e}"


# ─── Audio preprocessing ──────────────────────────────────────────────────────
def simple_noise_reduction(audio, sr, noise_duration=0.15, reduce_factor=0.9):
    if len(audio) == 0:
        return audio
    noise_samples = min(int(noise_duration * sr), len(audio))
    if noise_samples <= 0:
        return audio
    noise_profile = np.mean(np.abs(audio[:noise_samples]))
    return np.where(np.abs(audio) < noise_profile * reduce_factor, 0, audio)


def preprocess_audio(audio, sr, target_sr=16000, trim_db=20,
                     normalize=True, use_denoise=False):
    if audio is None or len(audio) == 0:
        return np.array([], dtype=np.float32), target_sr
    audio = np.asarray(audio, dtype=np.float32)
    if audio.ndim > 1:
        audio = librosa.to_mono(audio)
    if sr != target_sr:
        audio = librosa.resample(audio, orig_sr=sr, target_sr=target_sr)
        sr = target_sr
    audio, _ = librosa.effects.trim(audio, top_db=trim_db)
    if use_denoise:
        audio = simple_noise_reduction(audio, sr)
    if normalize:
        peak = np.max(np.abs(audio)) if len(audio) > 0 else 0
        if peak > 0:
            audio = audio / peak
    return audio.astype(np.float32), sr


def extract_features(audio_bytes, maxlength=250, n_mfcc=20):
    buf = io.BytesIO(audio_bytes)
    audio_raw, sr_raw = librosa.load(buf, sr=None, mono=True)
    print(f"[features] Loaded: {len(audio_raw)} samples @ {sr_raw} Hz")

    audio, sr = preprocess_audio(audio_raw, sr_raw,
                                  target_sr=16000, trim_db=20,
                                  normalize=True, use_denoise=False)
    if len(audio) == 0:
        raise ValueError("Audio is empty after preprocessing.")

    mfcc          = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=n_mfcc)
    mfcc_delta    = librosa.feature.delta(mfcc)
    mfcc_delta2   = librosa.feature.delta(mfcc, order=2)
    chroma        = librosa.feature.chroma_stft(y=audio, sr=sr, n_chroma=12)
    spec_contrast = librosa.feature.spectral_contrast(y=audio, sr=sr)
    rms           = librosa.feature.rms(y=audio)

    combined = np.vstack([mfcc, mfcc_delta, mfcc_delta2,
                          chroma, spec_contrast, rms])   # (80, T)

    print(f"[features] Matrix shape before pad/trim: {combined.shape}")

    if combined.shape[1] < maxlength:
        combined = np.pad(combined,
                          ((0, 0), (0, maxlength - combined.shape[1])),
                          mode='constant')
    else:
        combined = combined[:, :maxlength]

    # ✅ Return base shape (1, 80, 250) — channel dim added per-model in api_predict
    out = combined[np.newaxis, ...].astype(np.float32)
    print(f"[features] Base tensor: {out.shape}")   # (1, 80, 250)
    return out


def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


# ─── Routes ───────────────────────────────────────────────────────────────────
@app.route('/')
def index():
    return render_template('index.html')


@app.route('/api/health', methods=['GET'])
def api_health():
    return jsonify({'status': 'ok'})


@app.route('/api/models', methods=['GET'])
def api_models():
    result = {}
    for key, entry in MODELS.items():
        result[key] = {
            'name':        entry['name'],
            'description': entry['description'],
            'available':   os.path.exists(get_model_path(entry)),
            'file':        entry['file'],
        }
    return jsonify(result)


@app.route('/api/predict', methods=['POST'])
def api_predict():
    try:
        if 'file' not in request.files:
            return jsonify({'error': 'No file field in request'}), 400

        file      = request.files['file']
        model_key = request.form.get('model', 'cnn_bilstm')

        if not file or file.filename == '':
            return jsonify({'error': 'No file selected'}), 400

        if not allowed_file(file.filename):
            return jsonify({
                'error': f'Unsupported format. Allowed: {", ".join(sorted(ALLOWED_EXTENSIONS))}'
            }), 400

        if model_key not in MODELS:
            return jsonify({'error': f'Unknown model: "{model_key}"'}), 400

        audio_bytes = file.read()
        if not audio_bytes:
            return jsonify({'error': 'Uploaded file is empty'}), 400
        print(f"[predict] '{file.filename}' — {len(audio_bytes):,} bytes — model: {model_key}")

        # Load (or retrieve cached) model
        model, err = load_or_get_model(model_key)
        if err:
            return jsonify({'error': err}), 500

        # Extract features
        try:
            X = extract_features(audio_bytes)   # (1, 80, 250)
        except ValueError as e:
            return jsonify({'error': str(e)}), 400
        except Exception as e:
            tb = traceback.format_exc()
            print(f"[predict] Feature extraction failed:\n{tb}")
            return jsonify({'error': f'Feature extraction failed: {e}'}), 400

        # ✅ Adapt tensor shape to match this model's exact input
        #    CNN+BiLSTM → (None, 80, 250)   → X stays (1, 80, 250)
        #    ResNet V3  → (None, 80, 250, 1) → X becomes (1, 80, 250, 1)
        model_ndim = len(model.input_shape)   # 3 or 4
        if model_ndim == 4 and X.ndim == 3:
            X = X[..., np.newaxis]            # add channel dim
        elif model_ndim == 3 and X.ndim == 4:
            X = X[..., 0]                     # drop channel dim (safety)
        print(f"[predict] Input tensor shape: {X.shape}  |  model expects: {model.input_shape}")

        # Predict
        try:
            raw_pred = model.predict(X, verbose=0)
            print(f"[predict] Raw output: {raw_pred}")
            prob = float(raw_pred[0][0])
        except Exception as e:
            tb = traceback.format_exc()
            print(f"[predict] Prediction error:\n{tb}")
            return jsonify({'error': f'Model prediction failed: {e}'}), 500

        label      = 'FAKE' if prob >= 0.5 else 'REAL'
        confidence = max(prob, 1.0 - prob)   # symmetric at 0.5 boundary

        result = {
            'label':            label,
            'fake_probability': round(prob, 4),
            'real_probability': round(1.0 - prob, 4),
            'confidence':       round(confidence * 100, 2),
            'model_used':       MODELS[model_key]['name'],
            'filename':         secure_filename(file.filename),
        }
        print(f"[predict] Result: {result}")
        return jsonify(result)

    except Exception as e:
        tb = traceback.format_exc()
        print(f"[predict] Unexpected exception:\n{tb}")
        return jsonify({'error': str(e)}), 500


# ─── Entry point ──────────────────────────────────────────────────────────────
if __name__ == '__main__':
    print("\n=== Audio Deepfake Detector ===")
    print("=" * 50)
    print(f"Working directory: {os.path.abspath('.')}")

    for key, entry in MODELS.items():
        path   = entry['file']
        exists = "FOUND" if os.path.exists(path) else "NOT FOUND"
        print(f"  {entry['name']:20s}  {path}  [{exists}]")

    print("=" * 50)

    # ✅ Preload all available models at startup (warm first request)
    print("\n[startup] Preloading available models...")
    for key, entry in MODELS.items():
        if os.path.exists(entry['file']):
            load_or_get_model(key)
        else:
            print(f"[startup] Skipping '{entry['name']}' — file not found")

    print("\nServer: http://localhost:5000\n")
    app.run(debug=False, port=5000)