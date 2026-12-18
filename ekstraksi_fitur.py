import numpy as np
import librosa

N_MFCC = 20
MIN_SAMPEL = 2048


def param_fft(sr):
    # jendela analisis disesuaikan dengan sample rate
    n_fft = 512 if sr <= 8000 else 1024
    return n_fft, n_fft // 4


def muat_audio(sumber, sr):
    # baca audio (path atau file-like), jadikan mono, potong hening, normalisasi puncak
    y, _ = librosa.load(sumber, sr=sr, mono=True)
    yt, _ = librosa.effects.trim(y, top_db=30)
    if len(yt) >= MIN_SAMPEL:
        y = yt
    if len(y) < MIN_SAMPEL:
        y = np.pad(y, (0, MIN_SAMPEL - len(y)))
    puncak = np.max(np.abs(y)) + 1e-9
    return (y / puncak).astype(np.float32)


def ekstrak_fitur(y, sr):
    n_fft, hop = param_fft(sr)
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=N_MFCC, n_fft=n_fft,
                                hop_length=hop, n_mels=40)
    delta = librosa.feature.delta(mfcc, width=5, mode="nearest")
    zcr = librosa.feature.zero_crossing_rate(y, frame_length=n_fft, hop_length=hop)
    cent = librosa.feature.spectral_centroid(y=y, sr=sr, n_fft=n_fft, hop_length=hop)
    roll = librosa.feature.spectral_rolloff(y=y, sr=sr, n_fft=n_fft, hop_length=hop)
    rms = librosa.feature.rms(y=y, frame_length=n_fft, hop_length=hop)
    bagian = [mfcc.mean(axis=1), mfcc.std(axis=1),
              delta.mean(axis=1), delta.std(axis=1)]
    for f in (zcr, cent, roll, rms):
        bagian += [f.mean(axis=1), f.std(axis=1)]
    bagian.append(np.array([len(y) / sr]))
    return np.concatenate(bagian).astype(np.float32)


def nama_fitur():
    n = []
    for p in ("mfcc_mean", "mfcc_std", "delta_mean", "delta_std"):
        n += [f"{p}_{i + 1}" for i in range(N_MFCC)]
    for p in ("zcr", "centroid", "rolloff", "rms"):
        n += [f"{p}_mean", f"{p}_std"]
    n.append("durasi")
    return n
