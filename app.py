import glob
import html
import os

import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from ekstraksi_fitur import param_fft
from prediksi import AudioTidakValid, muat_paket, prediksi

st.set_page_config(page_title="KucingAI | Analisis Suara", layout="wide")

FOLDER = os.path.dirname(os.path.abspath(__file__))

MODEL = {
    "CatMeows (3 kondisi)": {
        "berkas": "model_catmeows.joblib",
        "awalan": "meows",
        "ringkas": "Mengenali konteks meong: rileks, menunggu makan, atau cemas.",
        "jumlah_kelas": "3 kondisi",
        "ambang": 0.50,
    },
    "CatSound (10 jenis vokalisasi)": {
        "berkas": "model_catsound.joblib",
        "awalan": "sound",
        "ringkas": "Membedakan sepuluh jenis vokalisasi, dari senang hingga memanggil anak.",
        "jumlah_kelas": "10 jenis suara",
        "ambang": 0.35,
    },
}


def pasang_gaya():
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Nunito:wght@500;600;700;800&display=swap');

        :root {
            --ink: #173c3b;
            --muted: #587270;
            --teal: #0d827b;
            --teal-dark: #09645f;
            --teal-soft: #e6f4f1;
            --orange: #e88751;
            --paper: #f4f8f6;
            --line: #dce9e5;
            --white: #ffffff;
        }
        html, body, [class*="css"] {
            font-family: "DM Sans", "Segoe UI", sans-serif;
            color: var(--ink);
        }
        .stApp {
            background:
                radial-gradient(ellipse at 92% 0%, rgba(13,130,123,.07), transparent 28rem),
                var(--paper);
        }
        [data-testid="stHeader"] { background: transparent; }
        [data-testid="stToolbar"] { right: 1rem; }
        .block-container {
            max-width: 1240px;
            padding: 2rem 2.4rem 4rem;
        }
        [data-testid="stSidebar"] {
            background: #fbfdfc;
            border-right: 1px solid var(--line);
        }
        [data-testid="stSidebar"] > div:first-child { padding-top: 1.5rem; }
        [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {
            color: var(--muted);
            line-height: 1.65;
        }
        .brand {
            display: flex;
            align-items: center;
            gap: .75rem;
            margin: .25rem 0 2.2rem;
        }
        .brand-mark {
            display: grid;
            place-items: center;
            width: 42px;
            height: 42px;
            color: white;
            background: var(--teal);
            border-radius: 14px;
            box-shadow: 0 5px 12px rgba(13,130,123,.2);
        }
        .brand-name {
            color: var(--ink);
            font: 800 1.15rem "Nunito", sans-serif;
            letter-spacing: -.03em;
        }
        .brand-subtitle {
            color: var(--muted);
            font-size: .73rem;
            margin-top: -.1rem;
        }
        .side-label, .eyebrow {
            color: var(--teal-dark);
            font-size: .72rem;
            font-weight: 700;
            letter-spacing: .12em;
            text-transform: uppercase;
        }
        .side-note {
            border: 1px solid var(--line);
            border-radius: 14px;
            background: white;
            padding: 1rem;
            margin-top: 1.5rem;
        }
        .side-note-title {
            color: var(--ink);
            font-weight: 700;
            font-size: .88rem;
            margin-bottom: .35rem;
        }
        .side-note p { font-size: .78rem; margin: 0; }
        .hero {
            position: relative;
            overflow: hidden;
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 2rem;
            min-height: 245px;
            padding: 2.5rem 3rem;
            margin: .25rem 0 1.5rem;
            border: 1px solid #d5e9e3;
            border-radius: 28px;
            background: linear-gradient(118deg, #e6f4f0 0%, #f7fbf8 66%, #fff5ec 100%);
        }
        .hero::after {
            content: "";
            position: absolute;
            width: 280px;
            height: 280px;
            right: -80px;
            top: -125px;
            border: 1px solid rgba(13,130,123,.14);
            border-radius: 50%;
            box-shadow: 0 0 0 26px rgba(13,130,123,.035), 0 0 0 54px rgba(13,130,123,.025);
        }
        .hero-copy { position: relative; z-index: 1; max-width: 690px; }
        .hero h1 {
            color: var(--ink);
            font: 800 clamp(2.2rem, 4vw, 3.35rem)/1.08 "Nunito", sans-serif;
            letter-spacing: -.045em;
            margin: .7rem 0 .75rem;
        }
        .hero p {
            color: #496765;
            font-size: 1rem;
            line-height: 1.7;
            max-width: 610px;
            margin: 0;
        }
        .hero-art {
            position: relative;
            z-index: 1;
            flex: 0 0 142px;
            display: grid;
            place-items: center;
            width: 142px;
            height: 142px;
            color: var(--teal);
            border: 1px solid rgba(13,130,123,.14);
            border-radius: 42px;
            background: rgba(255,255,255,.68);
            transform: rotate(4deg);
        }
        .section-heading {
            color: var(--ink);
            font: 800 1.45rem "Nunito", sans-serif;
            letter-spacing: -.025em;
            margin: .35rem 0 .15rem;
        }
        .section-subtitle { color: var(--muted); font-size: .9rem; }
        [data-testid="stTabs"] [role="tablist"] {
            gap: .35rem;
            border-bottom: 1px solid var(--line);
        }
        [data-testid="stTabs"] button[role="tab"] {
            color: #5c7471;
            font-weight: 600;
            padding: .8rem 1rem;
            border-radius: 12px 12px 0 0;
        }
        [data-testid="stTabs"] button[role="tab"][aria-selected="true"] {
            color: var(--teal-dark);
            background: #e7f3f0;
        }
        [data-testid="stTabs"] button[role="tab"]:focus-visible,
        button:focus-visible, input:focus-visible {
            outline: 3px solid rgba(13,130,123,.42) !important;
            outline-offset: 2px !important;
        }
        [data-testid="stMetric"] {
            background: white;
            border: 1px solid var(--line);
            border-radius: 18px;
            padding: 1rem 1.15rem;
            box-shadow: 0 5px 18px rgba(25,75,68,.035);
        }
        [data-testid="stMetricLabel"] { color: var(--muted); }
        [data-testid="stMetricValue"] {
            color: var(--teal-dark);
            font: 800 1.7rem "Nunito", sans-serif;
        }
        [data-testid="stFileUploader"] section {
            border: 1.5px dashed #9bc9bf;
            border-radius: 18px;
            background: #fbfefd;
        }
        [data-testid="stFileUploader"] section:hover {
            border-color: var(--teal);
            background: #f4fbf8;
        }
        [data-testid="stAudioInput"] {
            border: 1px solid var(--line);
            border-radius: 18px;
            background: white;
            padding: .7rem;
        }
        [data-testid="stAlert"] { border-radius: 14px; }
        [data-testid="stExpander"] {
            border: 1px solid var(--line);
            border-radius: 14px;
            background: white;
        }
        .result-card {
            border: 1px solid #cfe7df;
            border-radius: 20px;
            background: linear-gradient(145deg, #f1faf6, white);
            padding: 1.35rem 1.5rem;
            min-height: 142px;
        }
        .result-label {
            color: var(--muted);
            font-size: .78rem;
            font-weight: 700;
            letter-spacing: .08em;
            text-transform: uppercase;
        }
        .result-class {
            color: var(--teal-dark);
            font: 800 clamp(1.3rem, 2.5vw, 1.85rem) "Nunito", sans-serif;
            margin: .45rem 0 .35rem;
            overflow-wrap: anywhere;
        }
        .result-detail { color: var(--muted); font-size: .85rem; }
        .info-card {
            height: 100%;
            border: 1px solid var(--line);
            border-radius: 18px;
            background: white;
            padding: 1.2rem;
        }
        .info-card h3 {
            color: var(--ink);
            font: 800 1rem "Nunito", sans-serif;
            margin: 0 0 .45rem;
        }
        .info-card p {
            color: var(--muted);
            font-size: .86rem;
            line-height: 1.65;
            margin: 0;
        }
        .small-note { color: var(--muted); font-size: .82rem; line-height: 1.6; }
        .info-hint {
            color: #355d58;
            border: 1px solid #cfe7df;
            border-radius: 14px;
            background: #eaf5f1;
            padding: .85rem 1rem;
            font-size: .88rem;
            line-height: 1.55;
        }
        [data-testid="stImage"] img { border-radius: 14px; }
        @media (max-width: 720px) {
            .block-container { padding: 1rem 1rem 3rem; }
            .hero { min-height: auto; padding: 1.7rem; border-radius: 22px; }
            .hero-art { display: none; }
            .hero h1 { font-size: 2.15rem; }
            [data-testid="stTabs"] button[role="tab"] { padding: .7rem .55rem; font-size: .82rem; }
        }
        @media (prefers-reduced-motion: reduce) {
            *, *::before, *::after {
                scroll-behavior: auto !important;
                animation-duration: .01ms !important;
                transition-duration: .01ms !important;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_resource(show_spinner=False)
def ambil_model(berkas):
    return muat_paket(os.path.join(FOLDER, berkas))


def gambar_sinyal(hasil):
    y, sr = hasil["y"], hasil["sr"]
    n_fft, hop = param_fft(sr)
    fig, ax = plt.subplots(1, 2, figsize=(12, 3.6))
    fig.patch.set_facecolor("#ffffff")
    for axes in ax:
        axes.set_facecolor("#ffffff")
        axes.tick_params(colors="#587270", labelsize=8)
        axes.xaxis.label.set_color("#587270")
        axes.yaxis.label.set_color("#587270")
        axes.title.set_color("#173c3b")
        axes.grid(axis="y", color="#e5eeeb", linewidth=.7)
        axes.set_axisbelow(True)
        for spine in axes.spines.values():
            spine.set_color("#dce9e5")
    librosa.display.waveshow(y, sr=sr, ax=ax[0], color="#0d827b", alpha=.85)
    ax[0].set_title("Bentuk gelombang", loc="left", fontweight="bold", pad=12)
    ax[0].set_xlabel("Waktu (detik)")
    ax[0].set_ylabel("Amplitudo")
    spektrum = librosa.power_to_db(
        librosa.feature.melspectrogram(
            y=y, sr=sr, n_fft=n_fft, hop_length=hop, n_mels=40
        ),
        ref=np.max,
    )
    librosa.display.specshow(
        spektrum, sr=sr, hop_length=hop, x_axis="time", y_axis="mel",
        ax=ax[1], cmap="magma",
    )
    ax[1].set_title("Spektrogram mel", loc="left", fontweight="bold", pad=12)
    ax[1].set_xlabel("Waktu (detik)")
    fig.tight_layout(pad=1.6)
    return fig


def tampilkan_hasil(hasil, nama_model):
    ambang = MODEL[nama_model]["ambang"]
    yakin = hasil["peluang"] >= ambang
    st.markdown('<div class="eyebrow">Ringkasan analisis</div>', unsafe_allow_html=True)
    kiri, kanan = st.columns([1, 1.45], gap="large")
    with kiri:
        kelas = html.escape(str(hasil["kelas"]))
        if yakin:
            label, isi = "Kelas terprediksi", kelas
            detail = f"Keyakinan model: {hasil['peluang']:.0%}"
        else:
            label, isi = "Hasil belum dapat dipastikan", "Tidak dikenali"
            detail = f"Kemungkinan terbesar: {kelas} ({hasil['peluang']:.0%})"
        st.markdown(
            f"""
            <div class="result-card">
                <div class="result-label">{label} · {html.escape(nama_model)}</div>
                <div class="result-class">{isi}</div>
                <div class="result-detail">{detail}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.progress(hasil["peluang"], text="Tingkat keyakinan model")
        st.caption(f"Durasi audio yang dianalisis: {hasil['durasi_olah']:.1f} detik")
    with kanan:
        tabel = hasil["proba"].rename("Peluang").to_frame()
        st.bar_chart(tabel, horizontal=True, color="#0d827b")
    if not yakin:
        st.warning(
            f"Keyakinan model ({hasil['peluang']:.0%}) di bawah batas {ambang:.0%}. "
            "Rekaman ini mungkin bukan suara kucing atau berada di luar kelas yang dikenal model. "
            "Coba rekaman yang lebih bersih dan lebih dekat ke sumber suara."
        )
    st.markdown('<div class="section-heading">Jejak audio</div>', unsafe_allow_html=True)
    st.pyplot(gambar_sinyal(hasil), use_container_width=True)
    with st.expander("Lihat peluang untuk semua kelas"):
        st.dataframe(
            hasil["proba"].rename("Peluang").map(lambda nilai: f"{nilai:.1%}"),
            width="stretch",
        )


def tab_prediksi(nama_model, paket):
    st.markdown('<div class="section-heading">Mulai dari sebuah rekaman</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-subtitle">Unggah atau rekam suara kucing. Untuk hasil yang lebih baik, '
        'gunakan satu suara berdurasi 1–10 detik dengan kebisingan minimal.</div>',
        unsafe_allow_html=True,
    )
    st.write("")
    sumber = (
        st.radio(
            "Pilih sumber audio",
            ["Unggah file", "Rekam langsung"],
            horizontal=True,
            key="sumber_audio",
        )
        if hasattr(st, "audio_input")
        else "Unggah file"
    )
    data = nama = None
    if sumber == "Unggah file":
        berkas = st.file_uploader(
            "Pilih file audio",
            type=["wav", "mp3", "ogg", "flac"],
            help="Format yang didukung: WAV, MP3, OGG, dan FLAC.",
        )
        if berkas is not None:
            data, nama = berkas.getvalue(), berkas.name
    else:
        berkas = st.audio_input("Tekan tombol untuk mulai merekam")
        if berkas is not None:
            data, nama = berkas.getvalue(), "rekaman.wav"
    if data is None:
        st.markdown(
            '<div class="info-hint" role="status">Audio akan dianalisis setelah file dipilih '
            'atau rekaman selesai.</div>',
            unsafe_allow_html=True,
        )
        return
    st.audio(data)
    try:
        with st.spinner("Menganalisis audio — menyiapkan fitur dan membandingkan pola suara..."):
            hasil = prediksi(data, nama, paket)
    except AudioTidakValid as e:
        st.error(str(e))
        return
    tampilkan_hasil(hasil, nama_model)


def label_gambar(berkas):
    nama = os.path.basename(berkas).rsplit(".", 1)[0]
    return nama.split("_", 2)[-1].replace("_", " ").capitalize()


def tab_hasil(info, paket):
    ringkasan = paket["ringkasan"]
    st.markdown('<div class="section-heading">Cerita di balik model</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-subtitle">Ringkasan data dan evaluasi untuk model yang sedang dipilih.</div>',
        unsafe_allow_html=True,
    )
    st.write("")
    c1, c2, c3 = st.columns(3)
    c1.metric("Akurasi", f"{ringkasan['akurasi_nested_cv']:.1%}")
    c2.metric("Balanced accuracy", f"{ringkasan['balanced_accuracy_nested_cv']:.1%}")
    c3.metric("Macro-F1", f"{ringkasan['macro_f1_nested_cv']:.1%}")
    st.markdown(
        f"""
        <div class="small-note">
            <strong>{html.escape(str(ringkasan['dataset']))}</strong> ·
            {ringkasan['jumlah_rekaman']} rekaman · {ringkasan['jumlah_kelas']} kelas<br>
            Validasi: {html.escape(str(ringkasan['skema_validasi']))}. Peluang tebakan acak untuk
            {ringkasan['jumlah_kelas']} kelas adalah {1 / ringkasan['jumlah_kelas']:.0%}.
            Nilai evaluasi berasal dari nested cross-validation, bukan dari data pelatihan saja.
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown('<div class="section-heading">Galeri eksperimen</div>', unsafe_allow_html=True)
    berkas_gambar = sorted(
        glob.glob(os.path.join(FOLDER, "gambar", f"{info['awalan']}_*.png"))
    )
    berkas_gambar += sorted(glob.glob(os.path.join(FOLDER, "gambar", "09_*.png")))
    if not berkas_gambar:
        st.info("Folder `gambar/` belum berisi grafik hasil eksperimen.")
        return
    for indeks in range(0, len(berkas_gambar), 2):
        kolom = st.columns(2, gap="large")
        for kolom_gambar, berkas in zip(kolom, berkas_gambar[indeks:indeks + 2]):
            with kolom_gambar:
                with st.container(border=True):
                    st.image(berkas, caption=label_gambar(berkas), width="stretch")


def tab_tentang():
    st.markdown('<div class="section-heading">Cara kerja KucingAI</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-subtitle">Mengenali pola akustik, bukan menggantikan pemahaman '
        'tentang perilaku atau kesehatan kucing.</div>',
        unsafe_allow_html=True,
    )
    st.write("")
    kolom1, kolom2, kolom3 = st.columns(3, gap="medium")
    with kolom1:
        st.markdown(
            '<div class="info-card"><h3>01 · Dengarkan</h3><p>Audio diubah menjadi mono, '
            'bagian hening dipangkas, lalu sinyal disiapkan untuk dianalisis.</p></div>',
            unsafe_allow_html=True,
        )
    with kolom2:
        st.markdown(
            '<div class="info-card"><h3>02 · Ekstrak pola</h3><p>89 fitur merangkum MFCC, '
            'perubahan suara, energi, karakter spektrum, dan durasi.</p></div>',
            unsafe_allow_html=True,
        )
    with kolom3:
        st.markdown(
            '<div class="info-card"><h3>03 · Perkirakan kelas</h3><p>Random Forest membandingkan '
            'fitur tersebut dengan pola vokalisasi yang telah dipelajari.</p></div>',
            unsafe_allow_html=True,
        )
    st.write("")
    with st.expander("Data, batasan, dan penggunaan yang bertanggung jawab"):
        st.markdown(
            """
            - **CatMeows:** 440 rekaman dari 21 kucing dalam tiga situasi perekaman.
            - **CatSound:** 100 rekaman dengan 10 jenis vokalisasi.
            - Label CatMeows merujuk pada situasi perekaman, bukan penilaian emosi secara langsung.
            - Dataset yang terbatas dan kebisingan lingkungan dapat memengaruhi generalisasi serta ketepatan.
            - Model hanya mengenali kelas yang ada pada data latih dan tidak dirancang untuk menyaring suara non-kucing. Batas keyakinan hanya membantu menandai hasil yang meragukan, bukan memastikan sumber suara.
            - Gunakan hasil sebagai perkiraan, bukan diagnosis kesehatan atau kepastian perilaku.
            """
        )


def main():
    pasang_gaya()
    with st.sidebar:
        st.markdown(
            """
            <div class="brand">
                <div class="brand-mark" aria-hidden="true">
                    <svg width="23" height="23" viewBox="0 0 24 24" fill="none"
                         xmlns="http://www.w3.org/2000/svg">
                        <path d="M3 10v4h4l5 4V6l-5 4H3Z" stroke="currentColor"
                              stroke-width="1.8" stroke-linejoin="round"/>
                        <path d="M16 9a5 5 0 0 1 0 6M18.5 6.5a8.5 8.5 0 0 1 0 11"
                              stroke="currentColor" stroke-width="1.8" stroke-linecap="round"/>
                    </svg>
                </div>
                <div><div class="brand-name">KucingAI</div>
                <div class="brand-subtitle">Pahami suara mereka</div></div>
            </div>
            <div class="side-label">Pengaturan model</div>
            """,
            unsafe_allow_html=True,
        )
        pilihan = st.selectbox("Pilih model analisis", list(MODEL), label_visibility="collapsed")
        info = MODEL[pilihan]
        st.markdown(
            f"""
            <div class="side-note">
                <div class="side-note-title">{html.escape(info['jumlah_kelas'])}</div>
                <p>{html.escape(info['ringkas'])}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown(
            """
            <div class="side-note">
                <div class="side-note-title">Agar hasil lebih jelas</div>
                <p>Rekam dekat dengan sumber suara, hindari musik latar, dan pilih klip pendek.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown(
        f"""
        <section class="hero">
            <div class="hero-copy">
                <div class="eyebrow">Ruang analisis suara kucing</div>
                <h1>Setiap suara punya cerita.</h1>
                <p>{html.escape(info['ringkas'])} Unggah rekaman dan lihat pola akustiknya
                   dalam satu ruang yang mudah dipahami.</p>
            </div>
            <div class="hero-art" aria-hidden="true">
                <svg width="78" height="78" viewBox="0 0 80 80" fill="none"
                     xmlns="http://www.w3.org/2000/svg">
                    <path d="M10 40h8l8-13v26l-8-13h-8Z" fill="#0d827b"/>
                    <path d="M37 33a10 10 0 0 1 0 14M44 26a20 20 0 0 1 0 28M51 19a30 30 0 0 1 0 42"
                          stroke="#0d827b" stroke-width="4" stroke-linecap="round"/>
                    <circle cx="61" cy="21" r="4" fill="#e88751"/>
                </svg>
            </div>
        </section>
        """,
        unsafe_allow_html=True,
    )
    st.markdown('<div class="eyebrow">Pilih langkah berikutnya</div>', unsafe_allow_html=True)
    tab_prediksi_ui, tab_eksperimen, tab_tentang_ui = st.tabs(
        ["Analisis audio", "Eksperimen", "Tentang"]
    )
    paket = ambil_model(info["berkas"])
    with tab_prediksi_ui:
        tab_prediksi(pilihan, paket)
    with tab_eksperimen:
        tab_hasil(info, paket)
    with tab_tentang_ui:
        tab_tentang()


if __name__ == "__main__":
    main()