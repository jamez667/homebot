"""Face + voice embedders for the memory identity layer.

Two small ONNX models:
  - Face: InsightFace `w600k_r50` (buffalo_l recognition head), 512-d
    embedding, 112x112 RGB NCHW input scaled to [-1, 1].
  - Voice: Wespeaker ECAPA-TDNN voxceleb_ECAPA512_LM, 192-d embedding,
    80-dim log-mel-fbank input at 16 kHz, 25 ms window, 10 ms hop,
    per-utterance mean-normalised.

Both embedders return L2-normalised vectors so cosine similarity is a
direct dot product. Family-scale (~5 people) tolerates the simple
non-aligned face crop; if accuracy disappoints we'll add 5-point
landmark alignment.
"""

from __future__ import annotations

from typing import Optional

import cv2
import numpy as np
import onnxruntime as ort


def _l2(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-9 else v


class FaceEmbedder:
    """InsightFace w600k_r50 wrapper. Returns L2-normed 512-d embeddings."""

    def __init__(self, model_path: str, providers: Optional[list] = None) -> None:
        self.sess = ort.InferenceSession(
            model_path, providers=providers or ["CPUExecutionProvider"]
        )
        self.input_name = self.sess.get_inputs()[0].name
        self.dim = int(self.sess.get_outputs()[0].shape[-1])

    def embed_bgr(self, bgr_face: np.ndarray) -> np.ndarray:
        """Embed a BGR face crop. No alignment — caller should pass a
        square crop tight around the face. Returns L2-normed vector."""
        img = cv2.resize(bgr_face, (112, 112))
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        arr = (rgb.astype(np.float32) - 127.5) / 127.5
        arr = np.transpose(arr, (2, 0, 1))[None, ...]  # NCHW
        emb = self.sess.run(None, {self.input_name: arr})[0][0]
        return _l2(emb).astype(np.float32)


class VoiceEmbedder:
    """Wespeaker ECAPA-TDNN wrapper. Returns L2-normed 192-d embeddings.

    Mel-fbank computed inline (kaldi-style, 80 bins, 25 ms / 10 ms,
    Hamming window, per-utterance mean-subtract). Skips dither and
    pre-emphasis — close enough for family-scale ID against a clean
    desk mic (ReSpeaker).
    """

    SAMPLE_RATE = 16000
    N_MELS = 80
    WIN_SAMPLES = 400  # 25 ms @ 16 kHz
    HOP_SAMPLES = 160  # 10 ms @ 16 kHz

    def __init__(self, model_path: str, providers: Optional[list] = None) -> None:
        self.sess = ort.InferenceSession(
            model_path, providers=providers or ["CPUExecutionProvider"]
        )
        self.input_name = self.sess.get_inputs()[0].name
        self.dim = int(self.sess.get_outputs()[0].shape[-1])
        # Next-power-of-two FFT size ≥ WIN_SAMPLES (=512 here).
        n_fft = 1
        while n_fft < self.WIN_SAMPLES:
            n_fft *= 2
        self._n_fft = n_fft
        self._mel_fb = self._make_mel_fb()
        self._window = np.hamming(self.WIN_SAMPLES).astype(np.float32)

    def _make_mel_fb(self) -> np.ndarray:
        sr = self.SAMPLE_RATE
        n_bins = self._n_fft // 2 + 1
        fft_freqs = np.linspace(0, sr / 2, n_bins, dtype=np.float64)

        def hz_to_mel(f: np.ndarray) -> np.ndarray:
            return 2595.0 * np.log10(1.0 + f / 700.0)

        def mel_to_hz(m: np.ndarray) -> np.ndarray:
            return 700.0 * (10.0 ** (m / 2595.0) - 1.0)

        mel_pts = np.linspace(hz_to_mel(20.0), hz_to_mel(sr / 2), self.N_MELS + 2)
        hz_pts = mel_to_hz(mel_pts)
        fb = np.zeros((self.N_MELS, n_bins), dtype=np.float32)
        for i in range(self.N_MELS):
            lo, mid, hi = hz_pts[i], hz_pts[i + 1], hz_pts[i + 2]
            rise = (fft_freqs >= lo) & (fft_freqs <= mid)
            fb[i, rise] = (fft_freqs[rise] - lo) / max(mid - lo, 1e-9)
            fall = (fft_freqs >= mid) & (fft_freqs <= hi)
            fb[i, fall] = (hi - fft_freqs[fall]) / max(hi - mid, 1e-9)
        return fb

    def _log_mel(self, audio: np.ndarray) -> np.ndarray:
        win = self.WIN_SAMPLES
        hop = self.HOP_SAMPLES
        n_frames = 1 + (len(audio) - win) // hop
        if n_frames < 1:
            return np.zeros((0, self.N_MELS), dtype=np.float32)
        # Build frames without copying yet (stride trick), then copy once.
        frames = np.lib.stride_tricks.as_strided(
            audio,
            shape=(n_frames, win),
            strides=(audio.strides[0] * hop, audio.strides[0]),
        ).copy()
        frames *= self._window
        spec = np.fft.rfft(frames, n=self._n_fft)
        power = (spec.real**2 + spec.imag**2).astype(np.float32)
        mel = power @ self._mel_fb.T  # (n_frames, N_MELS)
        return np.log(mel + 1e-6).astype(np.float32)

    def embed(self, audio: np.ndarray) -> Optional[np.ndarray]:
        """Embed mono audio (int16 or float32, any length ≥ ~0.25 s @ 16k)."""
        if audio.dtype != np.float32:
            if audio.dtype == np.int16:
                audio = audio.astype(np.float32) / 32768.0
            else:
                audio = audio.astype(np.float32)
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        feats = self._log_mel(audio)
        if feats.shape[0] < 25:  # < 250 ms — too short for a stable embed
            return None
        feats = feats - feats.mean(axis=0, keepdims=True)  # CMVN
        emb = self.sess.run(None, {self.input_name: feats[None, ...]})[0][0]
        return _l2(emb).astype(np.float32)


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity between two L2-normed embeddings = dot product."""
    return float(np.dot(a, b))
