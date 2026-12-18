"""Logika prediksi: membaca audio, mengekstrak fitur, dan menghitung probabilitas kelas."""
import os
import tempfile

import joblib
import librosa
import numpy as np
import pandas as pd
import soundfile as sf

from ekstraksi_fitur import muat_audio, ekstrak_fitur

MAKS_DETIK = 30      # batas durasi file yang diterima
MIN_DETIK = 0.3      # rekaman lebih pendek dari ini dianggap tidak cukup informatif


class AudioTidakValid(Exception):
    """Dilempar bila file audio tidak bisa dipakai; pesannya aman ditampilkan ke pengguna."""


def muat_paket(berkas):
    return joblib.load(berkas)


def _simpan_sementara(data, nama):
    ekstensi = os.path.splitext(nama)[1].lower() or ".wav"
    with tempfile.NamedTemporaryFile(delete=False, suffix=ekstensi) as f:
        f.write(data)
        return f.name


def prediksi(data, nama, paket):
    """data: isi file (bytes), nama: nama file, paket: isi model_*.joblib."""
    path = _simpan_sementara(data, nama)
    try:
        try:
            durasi_asli = float(sf.info(path).duration)
        except Exception:
            durasi_asli = None            # beberapa format dibaca lewat jalur lain oleh librosa
        if durasi_asli is not None:
            if durasi_asli > MAKS_DETIK:
                raise AudioTidakValid(f"Durasi file {durasi_asli:.0f} detik terlalu panjang. "
                                      f"Gunakan rekaman maksimal {MAKS_DETIK} detik.")
            if durasi_asli < MIN_DETIK:
                raise AudioTidakValid("Rekaman terlalu pendek untuk dianalisis.")
        sr = paket["sr"]
        try:
            mentah, _ = librosa.load(path, sr=sr, mono=True)
            y = muat_audio(path, sr)
        except Exception:
            raise AudioTidakValid("File audio tidak dapat dibaca. Coba format WAV atau MP3.")
        if float(np.max(np.abs(mentah))) < 1e-3:
            raise AudioTidakValid("Rekaman nyaris sunyi, tidak ada suara yang bisa dianalisis.")
        fitur = ekstrak_fitur(y, sr).reshape(1, -1)
        proba = paket["model"].predict_proba(fitur)[0]
        hasil = pd.Series(proba, index=paket["kelas"]).sort_values(ascending=False)
        return {"y": y, "sr": sr, "proba": hasil,
                "kelas": hasil.index[0], "peluang": float(hasil.iloc[0]),
                "durasi_asli": durasi_asli, "durasi_olah": len(y) / sr}
    finally:
        try:
            os.remove(path)
        except OSError:
            pass
