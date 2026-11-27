import io
import unittest
import numpy as np
import soundfile as sf

import app as voiceguard


def make_test_wav(duration_sec=1.0, sr=16000, freq=440.0) -> bytes:
    t = np.linspace(0, duration_sec, int(sr * duration_sec), endpoint=False, dtype=np.float32)
    wave = 0.5 * np.sin(2 * np.pi * freq * t)
    buf = io.BytesIO()
    sf.write(buf, wave, sr, format="WAV")
    buf.seek(0)
    return buf.read()


class VoiceGuardTests(unittest.TestCase):
    def setUp(self):
        voiceguard.app.config["TESTING"] = True
        self.client = voiceguard.app.test_client()

    def test_health_and_index(self):
        res_health = self.client.get("/api/health")
        self.assertEqual(res_health.status_code, 200)
        self.assertEqual(res_health.get_json(), {"status": "ok"})

        res_index = self.client.get("/")
        self.assertEqual(res_index.status_code, 200)

    def test_models_endpoint(self):
        res = self.client.get("/api/models")
        self.assertEqual(res.status_code, 200)
        data = res.get_json()
        self.assertIn("cnn_bilstm", data)
        self.assertIn("resnet", data)
        self.assertTrue(data["cnn_bilstm"]["available"])
        self.assertTrue(data["resnet"]["available"])

    def test_feature_extraction_shape(self):
        wav_bytes = make_test_wav()
        features = voiceguard.extract_features(wav_bytes)
        self.assertEqual(features.shape, (1, 80, 250))
        self.assertEqual(features.dtype, np.float32)

    def test_predict_validation_errors(self):
        self.assertEqual(self.client.post("/api/predict").status_code, 400)
        res_bad_ext = self.client.post(
            "/api/predict",
            data={"file": (io.BytesIO(b"123"), "test.txt"), "model": "cnn_bilstm"},
            content_type="multipart/form-data",
        )
        self.assertEqual(res_bad_ext.status_code, 400)

        res_empty = self.client.post(
            "/api/predict",
            data={"file": (io.BytesIO(b""), "empty.wav"), "model": "cnn_bilstm"},
            content_type="multipart/form-data",
        )
        self.assertEqual(res_empty.status_code, 400)

    def test_predict_end_to_end_both_models(self):
        wav_bytes = make_test_wav()
        for model_key in ("cnn_bilstm", "resnet"):
            res = self.client.post(
                "/api/predict",
                data={"file": (io.BytesIO(wav_bytes), "sample.wav"), "model": model_key},
                content_type="multipart/form-data",
            )
            self.assertEqual(res.status_code, 200, res.get_data(as_text=True))
            body = res.get_json()
            self.assertIn(body["label"], ("REAL", "FAKE"))
            self.assertAlmostEqual(body["fake_probability"] + body["real_probability"], 1.0, places=3)


if __name__ == "__main__":
    unittest.main()
