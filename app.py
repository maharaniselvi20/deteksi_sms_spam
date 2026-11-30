"""SMS Guard - Deteksi SMS Spam Berbahasa Indonesia (TF-IDF + Multinomial Naive Bayes)."""
from supabase import create_client
import csv
import json
import pickle
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import streamlit as st

# ==========================================
# 1. KONFIGURASI
# ==========================================

st.set_page_config(page_title="SMS Guard", page_icon="🛡️", layout="wide")
BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "model"

MODEL_PATH = MODEL_DIR / "model_spam.pkl"
EVALUATION_PATH = MODEL_DIR / "evaluasi_model.json"
FEEDBACK_PATH = MODEL_DIR / "feedback_sms.csv"
HISTORY_PATH = MODEL_DIR / "riwayat_pengujian.csv"

FEEDBACK_COLUMNS = ["tanggal", "pesan", "prediksi", "label_sebenarnya", "benar"]
HISTORY_COLUMNS = [
    "tanggal",
    "pesan",
    "hasil_deteksi",
    "probabilitas_normal",
    "probabilitas_spam",
]
# ==========================================
# KONEKSI SUPABASE
# ==========================================

@st.cache_resource
def koneksi_supabase():
    url = st.secrets["SUPABASE_URL"]
    key = st.secrets["SUPABASE_KEY"]
    return create_client(url, key)

supabase = koneksi_supabase()

# Server Streamlit Cloud memakai UTC, jadi waktu dipaksa ke WIB.
WIB = timezone(timedelta(hours=7))

# Tema (warna dasar, tombol, input) diatur di .streamlit/config.toml.
# CSS di bawah hanya untuk elemen khusus buatan sendiri.
CSS = """
header, footer { visibility: hidden; }

.block-container {
    max-width: 1450px;
    padding-top: 1.2rem;
    padding-bottom: 1rem;
}

/* Judul */
.main-title { text-align: center; margin-bottom: 22px; }
.main-title h1 { font-size: 32px; font-weight: 750; margin-bottom: 3px; }
.main-title p { color: #64748b; font-size: 14px; }

/* Panel & kotak metrik */
div[data-testid="stVerticalBlockBorderWrapper"],
div[data-testid="stMetric"] {
    background: #ffffff;
    border: 1px solid #e2e8f0;
    border-radius: 12px;
}
div[data-testid="stVerticalBlockBorderWrapper"] { padding: 16px 18px; }
div[data-testid="stMetric"] { padding: 10px; }

.section-heading { font-size: 20px; font-weight: 700; }
.section-subtitle { color: #64748b; font-size: 13px; margin-bottom: 12px; }

/* Tombol */
.stButton > button,
.stFormSubmitButton > button {
    background: #2563eb;
    color: #ffffff;
    border: none;
    border-radius: 8px;
    min-height: 40px;
    font-weight: 600;
}
.stButton > button:hover,
.stFormSubmitButton > button:hover {
    background: #1d4ed8;
    color: #ffffff;
}

/* Kotak hasil deteksi */
.result-box {
    border-radius: 10px;
    text-align: center;
    padding: 20px 12px;
    margin: 12px 0;
}
.result-normal {
    background: #f0fdf4;
    border: 1px solid #bbf7d0;
}

.result-penipuan {
    background: #fff7ed;
    border: 1px solid #fed7aa;
}

.result-spam {
    background: #fef2f2;
    border: 1px solid #fecaca;
}

.result-icon { font-size: 34px; }
.result-box h2 { font-size: 27px; margin: 5px 0; }

.result-normal h2 { color: #15803d; }
.result-penipuan h2 { color: #ea580c; }
.result-spam h2 { color: #dc2626; }
.result-box p { color: #475569; font-size: 13px; }

/* Ukuran dan posisi teks probabilitas */
div[data-testid="stMetric"] {
    text-align: center !important;
}

div[data-testid="stMetric"] label {
    width: 100% !important;
    justify-content: center !important;
    text-align: center !important;
}

div[data-testid="stMetricLabel"] {
    width: 100% !important;
    justify-content: center !important;
    text-align: center !important;
}

div[data-testid="stMetricValue"] {
    width: 100% !important;
    justify-content: center !important;
    text-align: center !important;
}

div[data-testid="stMetricValue"] > div {
    width: 100% !important;
    text-align: center !important;
    font-size: 17px !important;
}

.info-text {
    color: #64748b;
    font-size: 11px;
    text-align: center;
    margin-top: 15px;
}

/* Paksa seluruh isi metric berada di tengah */
div[data-testid="stMetric"] [data-testid="stMetricContent"] {
    display: flex !important;
    flex-direction: column !important;
    align-items: center !important;
    text-align: center !important;
}

div[data-testid="stMetric"] [data-testid="stMetricLabel"] {
    display: flex !important;
    justify-content: center !important;
    align-items: center !important;
    width: 100% !important;
    text-align: center !important;
}

div[data-testid="stMetric"] [data-testid="stMetricValue"] {
    display: flex !important;
    justify-content: center !important;
    align-items: center !important;
    width: 100% !important;
    text-align: center !important;
    font-size: 17px !important;
}

div[data-testid="stMetric"] [data-testid="stMetricValue"] > div {
    text-align: center !important;
}
"""

st.markdown(f"<style>{CSS}</style>", unsafe_allow_html=True)


def get_admin_password() -> str:
    """Password admin dari Streamlit Secrets (kosong jika belum diatur)."""
    try:
        return st.secrets.get("ADMIN_PASSWORD", "")
    except Exception:  # secrets.toml belum dibuat (mis. saat jalan lokal)
        return ""


ADMIN_PASSWORD = get_admin_password()


# ==========================================
# 2. MODEL, EVALUASI, SESSION STATE
# ==========================================

@st.cache_resource
def load_model():
    with open(MODEL_PATH, "rb") as file:
        return pickle.load(file)


@st.cache_data
def load_evaluasi():
    with open(EVALUATION_PATH, "r", encoding="utf-8") as file:
        return json.load(file)


model = load_model()
st.session_state.setdefault("hasil_terakhir", None)
st.session_state.setdefault("admin_login", False)
st.session_state.setdefault("tampilkan_login", False)


# ==========================================
# 3. FUNGSI BANTU
# ==========================================

def waktu_sekarang() -> str:
    return datetime.now(WIB).strftime("%Y-%m-%d %H:%M:%S")


def tambah_baris_csv(path: Path, kolom: list, baris: list) -> None:
    """Tambah satu baris ke CSV; header ditulis otomatis jika file baru/kosong."""
    path.parent.mkdir(parents=True, exist_ok=True)
    file_baru = not path.exists() or path.stat().st_size == 0

    with open(path, "a", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        if file_baru:
            writer.writerow(kolom)
        writer.writerow(baris)


def baca_csv(path: Path) -> pd.DataFrame:
    if path.exists() and path.stat().st_size > 0:
        return pd.read_csv(path)
    return pd.DataFrame()


def tombol_unduh(df: pd.DataFrame, label: str, nama_file: str) -> None:
    st.download_button(
        label,
        data=df.to_csv(index=False).encode("utf-8-sig"),  # aman dibuka di Excel
        file_name=nama_file,
        mime="text/csv",
    )



def klasifikasi(pesan: str) -> dict:
    probabilitas = dict(
        zip(model.classes_, model.predict_proba([pesan])[0])
    )

    skor_normal = float(probabilitas.get(0, 0.0))
    skor_penipuan = float(probabilitas.get(1, 0.0))
    skor_spam = float(probabilitas.get(2, 0.0))

    kelas = max(probabilitas, key=probabilitas.get)

    nama_kelas = {
        0: "NORMAL",
        1: "PENIPUAN",
        2: "SPAM"
    }

    return {
        "pesan": pesan,
        "hasil": nama_kelas[kelas],
        "skor_normal": skor_normal,
        "skor_penipuan": skor_penipuan,
        "skor_spam": skor_spam,
    }


def simpan_riwayat(data: dict) -> None:
    try:
        supabase.table("riwayat_pengujian").insert({
            "pesan": data["pesan"],
            "hasil_deteksi": data["hasil"],
            "probabilitas_normal": round(data["skor_normal"] * 100, 2),
            "probabilitas_penipuan": round(data["skor_penipuan"] * 100, 2),
            "probabilitas_spam": round(data["skor_spam"] * 100, 2),
        }).execute()

    except Exception as e:
        st.error(f"Gagal menyimpan riwayat ke Supabase: {e}")


def simpan_feedback(pesan: str, prediksi: str, label_asli: str) -> None:
    try:
        supabase.table("feedback_sms").insert({
            "pesan": pesan,
            "prediksi": prediksi,
            "label_sebenarnya": label_asli,
            "benar": prediksi == label_asli,
        }).execute()

    except Exception as e:
        st.error(f"Gagal menyimpan feedback ke Supabase: {e}")

# ==========================================
# 4. HEADER & LOGIN ADMIN
# ==========================================

st.markdown("""
<div class="main-title">
    <h1>🛡️ SMS GUARD</h1>
    <p>Deteksi SMS Spam Berbahasa Indonesia Berbasis Machine Learning</p>
</div>
""", unsafe_allow_html=True)

_, kolom_admin = st.columns([5, 1])

with kolom_admin:
    if st.session_state.admin_login:
        if st.button("🚪 LOGOUT", width="stretch"):
            st.session_state.admin_login = False
            st.session_state.tampilkan_login = False
            st.rerun()
    elif st.button("🔐 ADMIN", width="stretch"):
        st.session_state.tampilkan_login = True

if st.session_state.tampilkan_login and not st.session_state.admin_login:
    with st.container(border=True):
        st.markdown("### 🔐 Login Administrator")

        with st.form("form_login_admin"):
            password_admin = st.text_input("Password Admin", type="password")
            login = st.form_submit_button("MASUK", width="stretch")

            if login:
                if ADMIN_PASSWORD and password_admin == ADMIN_PASSWORD:
                    st.session_state.admin_login = True
                    st.session_state.tampilkan_login = False
                    st.rerun()
                else:
                    st.error("Password salah atau belum dikonfigurasi.")


# ==========================================
# 5. HALAMAN UTAMA (ANALISIS | HASIL | FEEDBACK)
# ==========================================
if not st.session_state.admin_login:
                kolom_analisis, kolom_hasil, kolom_feedback = st.columns(
                    [1.05, 1.0, 1.0], gap="medium"
                )

                with kolom_analisis:
                    with st.container(border=True, height=455):
                        st.markdown(
                            '<div class="section-heading">📩 Analisis Pesan</div>'
                            '<div class="section-subtitle">Masukkan pesan SMS yang ingin diperiksa.</div>',
                            unsafe_allow_html=True,
                        )

                        pesan = st.text_area(
                            "Pesan SMS",
                            placeholder="Contoh: Selamat! Anda mendapatkan hadiah undian...",
                            height=190,
                            label_visibility="collapsed",
                            key="input_pesan",
                        )
                        deteksi = st.button("🔍 DETEKSI SEKARANG", width="stretch")
                        st.caption("🔒 Analisis menggunakan TF-IDF dan Multinomial Naive Bayes.")

                # Proses deteksi harus berjalan sebelum kolom hasil & feedback digambar.
                if deteksi:
                    if pesan.strip():
                        st.session_state.hasil_terakhir = klasifikasi(pesan)
                        simpan_riwayat(st.session_state.hasil_terakhir)
                    else:
                        st.warning("Masukkan pesan SMS terlebih dahulu.")

                data = st.session_state.hasil_terakhir

                with kolom_hasil:
                    with st.container(border=True, height=455):
                        st.markdown(
                            '<div class="section-heading">📊 Hasil Deteksi</div>'
                            '<div class="section-subtitle">Hasil klasifikasi pesan SMS secara otomatis.</div>',
                            unsafe_allow_html=True,
                        )

                        if data:
                            if data["hasil"] == "NORMAL":
                                css = "result-normal"
                                ikon = "✓"
                                skor = data["skor_normal"]
                                deskripsi = "Pesan terdeteksi sebagai pesan normal."

                            elif data["hasil"] == "PENIPUAN":
                                css = "result-penipuan"
                                ikon = "⚠"
                                skor = data["skor_penipuan"]
                                deskripsi = "Pesan terindikasi sebagai penipuan."

                            else:
                                css = "result-spam"
                                ikon = "⚠"
                                skor = data["skor_spam"]
                                deskripsi = "Pesan terindikasi sebagai spam atau promosi."
                           
                            st.markdown(f"""
                            <div class="result-box {css}">
                                <div class="result-icon">{ikon}</div>
                                <h2>{data["hasil"]}</h2>
                                <p>{deskripsi}</p>
                            </div>
                            """, unsafe_allow_html=True)

                            st.markdown("**Probabilitas kategori**")

                            c1, c2, c3 = st.columns(3)

                            c1.metric("NORMAL", f"{data['skor_normal'] * 100:.2f}%")
                            c2.metric("PENIPUAN", f"{data['skor_penipuan'] * 100:.2f}%")
                            c3.metric("SPAM", f"{data['skor_spam'] * 100:.2f}%")

                            st.progress(min(max(skor, 0.0), 1.0))
                            st.caption(f"Probabilitas kategori: {skor * 100:.2f}%")
                        else:
                            st.markdown("""
                            <div class="result-box result-normal">
                                <div class="result-icon">🔎</div>
                                <h2 style="font-size:22px;">Menunggu Analisis</h2>
                                <p>Hasil deteksi akan ditampilkan di sini.</p>
                            </div>
                            """, unsafe_allow_html=True)

                            st.markdown("**Informasi Model**")
                            st.markdown(
                                "🤖 Algoritma: Multinomial Naive Bayes  \n"
                                "📚 Ekstraksi fitur: TF-IDF  \n"
                                "💬 Dataset: SMS Bahasa Indonesia"
                            )

                with kolom_feedback:
                    with st.container(border=True, height=455):
                        st.markdown(
                            '<div class="section-heading">📝 Feedback</div>'
                            '<div class="section-subtitle">Berikan penilaian terhadap hasil deteksi.</div>',
                            unsafe_allow_html=True,
                        )

                        if data:
                            st.markdown("**Apakah hasil deteksi sudah benar?**")
                            st.caption("Pilih kategori SMS yang sebenarnya.")

                            with st.form("form_feedback"):
                                label_asli = st.selectbox(
                                    "Kategori sebenarnya",
                                    ["NORMAL", "PENIPUAN", "SPAM"]
                                )
                                kirim_feedback = st.form_submit_button("KIRIM FEEDBACK", width="stretch")

                                if kirim_feedback:
                                    simpan_feedback(data["pesan"], data["hasil"], label_asli)
                                    st.success("✓ Feedback berhasil disimpan!")
                        else:
                            st.info("Lakukan deteksi pesan terlebih dahulu untuk memberikan feedback.")


# ==========================================
# 6. DASHBOARD ADMIN
# ==========================================

if st.session_state.admin_login:
    st.divider()
    st.markdown("""
    <div class="main-title">
        <h1>📊 DASHBOARD ADMIN</h1>
        <p>Pengelolaan dan evaluasi sistem SMS Guard</p>
    </div>
    """, unsafe_allow_html=True)

    tab_model, tab_feedback, tab_riwayat = st.tabs([
        "📈 Evaluasi Model Awal",
        "📝 Evaluasi Feedback",
        "📂 Riwayat Pengujian",
    ])

    # ---- Evaluasi model awal ----
    with tab_model:
        evaluasi = load_evaluasi()

        st.subheader("Performa Model Machine Learning")
        st.metric("Akurasi Model", f"{evaluasi['akurasi'] * 100:.2f}%")

        c1, c2, c3 = st.columns(3)
        c1.metric("Total Dataset", evaluasi["jumlah_dataset"])
        c2.metric("Data Training", evaluasi["data_training"])
        c3.metric("Data Testing", evaluasi["data_testing"])

        st.divider()
        st.markdown("### Classification Report")

        report = evaluasi["classification_report"]
        tabel = []
        for label in evaluasi["labels"]:
            nama_label = {
                    0: "NORMAL",
                    1: "PENIPUAN",
                    2: "SPAM"
                }

            nilai = report[nama_label[int(label)]]
            tabel.append({
                "Kelas": str(label),
                "Precision": round(nilai["precision"], 3),
                "Recall": round(nilai["recall"], 3),
                "F1-Score": round(nilai["f1-score"], 3),
                "Support": int(nilai["support"]),
            })
        st.dataframe(tabel, width="stretch", hide_index=True)

        st.divider()
        st.markdown("### Confusion Matrix")
        st.dataframe(evaluasi["confusion_matrix"], width="stretch", hide_index=True)

    # ---- Evaluasi feedback ----
    
    with tab_feedback:
        st.subheader("Hasil Penilaian Pengguna")

        try:
            data_feedback = (
                supabase.table("feedback_sms")
                .select("*")
                .order("tanggal", desc=True)
                .execute()
            )

            feedback = pd.DataFrame(data_feedback.data)

            if feedback.empty:
                st.info("Belum ada feedback yang tersimpan.")
            else:
                total = len(feedback)

                benar = int(
                    feedback["benar"].astype(str).str.lower().isin(["true", "1"]).sum()
                )

                persen_benar = benar / total * 100

                a, b, c = st.columns(3)
                a.metric("Total Feedback", total)
                b.metric("Prediksi Benar", benar)
                c.metric("Prediksi Salah", total - benar)

                st.metric(
                    "Kesesuaian Prediksi dengan Feedback",
                    f"{persen_benar:.2f}%"
                )

                st.progress(persen_benar / 100)

                st.caption(
                    "Persentase dihitung berdasarkan penilaian yang diberikan pengguna."
                )

                st.divider()
                st.markdown("### Data Feedback")

                st.dataframe(feedback, width="stretch", hide_index=True)

                tombol_unduh(
                    feedback,
                    "⬇️ Download Data Feedback CSV",
                    "data_feedback_sms.csv"
                )

        except Exception as e:
            st.error(f"Gagal mengambil feedback dari Supabase: {e}")

    # ---- Riwayat pengujian ----
    with tab_riwayat:
        st.subheader("Riwayat Pengujian SMS")

        try:
            data_riwayat = (
                supabase.table("riwayat_pengujian")
                .select("*")
                .order("tanggal", desc=True)
                .execute()
            )

            riwayat = pd.DataFrame(data_riwayat.data)

            if riwayat.empty:
                st.info("Belum ada riwayat pengujian.")
            else:
                st.metric("Total Pengujian", len(riwayat))
                st.dataframe(riwayat, width="stretch", hide_index=True)

                tombol_unduh(
                    riwayat,
                    "⬇️ DOWNLOAD RIWAYAT PENGUJIAN CSV",
                    "riwayat_pengujian_sms.csv"
                )

        except Exception as e:
            st.error(f"Gagal mengambil riwayat dari Supabase: {e}")

# ==========================================
# 7. FOOTER
# ==========================================

st.markdown(
    '<div class="info-text">SMS GUARD © 2026 | Machine Learning Project</div>',
    unsafe_allow_html=True,
)