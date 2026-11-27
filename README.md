![VoiceGuard Banner](assets/banner.jpg)

# VoiceGuard — Audio Deepfake Detector

A production-grade web application for detecting AI-generated (fake) audio using the CNN+BiLSTM and ResNet models trained in `speech-recognition-models.ipynb`.

---

## Setup

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Place your trained model files in this directory
```
deepfake-detector/
├── app.py
├── requirements.txt
├── audio_deepfake_cnn_bilstm_new.keras   ← CNN + BiLSTM model
├── audio_deepfake_resnet.keras           ← ResNet V3 model
└── templates/
    └── index.html
```

The model files are saved by the notebook as:
- `/kaggle/working/audio_deepfake_cnn_bilstm_new.keras`
- `/kaggle/working/audio_deepfake_resnet.keras`

Download them from Kaggle and put them in the same folder as `app.py`.

### 3. Run the server
```bash
python app.py
```

### 4. Open in browser
```
http://localhost:5000
```

---

## Features

- **2 models**: CNN+BiLSTM and ResNet V3 (choose at runtime)
- **80-channel feature pipeline** (same as notebook):
  - MFCC (20) + Δ MFCC (20) + Δ² MFCC (20) + Chroma (12) + Spectral Contrast (7) + RMS (1)
- **Supported formats**: WAV, MP3, FLAC, OGG, M4A
- **Preprocessing**: resample → 16kHz, trim silence, normalize
- **Beautiful dark UI** with real-time probability bars and confidence score

---

## API

### GET `/api/models`
Returns availability of each model file.

### POST `/api/predict`
| Field   | Type      | Description                    |
|---------|-----------|-------------------------------|
| `file`  | file      | Audio file (multipart/form)    |
| `model` | string    | `cnn_bilstm` or `resnet`       |

Response:
```json
{
  "label": "FAKE",
  "fake_probability": 0.923,
  "real_probability": 0.077,
  "confidence": 92.30,
  "model_used": "CNN + BiLSTM",
  "filename": "audio.wav"
}
```
