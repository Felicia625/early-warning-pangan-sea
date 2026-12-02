"""Website Sistem Peringatan Dini Lonjakan Harga Pangan Asia Tenggara (Streamlit).
Jalankan lokal:  streamlit run app.py   (dari dalam folder deploy/)
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

BASE = Path(__file__).parent
st.set_page_config(page_title="Pantauan Harga Pangan Asia Tenggara", page_icon="🌾", layout="wide")


@st.cache_data
def load_data():
    pred = pd.read_csv(BASE / "predictions.csv", parse_dates=["month"])
    meta = json.loads((BASE / "metrics.json").read_text(encoding="utf-8"))
    return pred, meta


@st.cache_resource
def load_model():
    path = BASE / "model_simulasi.joblib"
    return joblib.load(path) if path.exists() else None


def logit(p):
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p)).reshape(-1, 1)


def level_of(p, batas, label):
    if p < batas[1]:
        return label[0]
    if p < batas[2]:
        return label[1]
    return label[2]


FITUR_LABEL_AWAM = {
    "mom_1": "Perubahan harga dibanding bulan lalu",
    "d_lag_6": "Perubahan harga dibanding 6 bulan lalu",
    "dev_roll_6": "Posisi harga dibanding rata-rata 6 bulan",
    "roll_std_3": "Seberapa sering harga berubah dalam 3 bulan",
    "peer_spike_share": "Bagian pasar pembanding yang mengalami kenaikan besar (0–1)",
    "peer_mom1": "Perubahan harga di pasar pembanding",
    "mom_3": "Perubahan harga selama 3 bulan",
    "yoy_12": "Perubahan harga dibanding setahun lalu",
    "dev_roll_3": "Posisi harga dibanding rata-rata 3 bulan",
    "roll_std_6": "Seberapa sering harga berubah dalam 6 bulan",
    "nat_mom1_lag1": "Perubahan harga rata-rata di negara tersebut",
    "spike_cnt_3": "Jumlah kenaikan besar dalam 3 bulan terakhir",
    "spike_cnt_6": "Jumlah kenaikan besar dalam 6 bulan terakhir",
    "drop_now": "Harga turun lebih dari 10% bulan ini",
    "series_vol_train": "Tingkat perubahan harga yang biasa terjadi",
    "is_imputed": "Data bulan ini diisi dari catatan bulan sebelumnya",
    "is_outlier": "Harga bulan ini terdeteksi tidak biasa",
}

def render_sim_input(container, feat, inf):
    """Render input simulasi dengan batas nilai yang aman agar input tetap valid."""
    label_awam = FITUR_LABEL_AWAM.get(feat, inf["label"])
    if feat in ("is_imputed", "is_outlier", "drop_now"):
        return float(container.checkbox(label_awam, value=bool(round(inf["default"]))))

    if feat == "peer_spike_share":
        min_v, max_v = 0.0, 1.0
    elif feat in ("roll_std_3", "roll_std_6", "series_vol_train"):
        min_v, max_v = 0.0, 5.0
    elif feat in ("spike_cnt_3", "spike_cnt_6"):
        min_v, max_v = 0.0, 6.0
    else:
        min_v, max_v = -3.0, 3.0

    val_def = float(np.clip(inf["default"], min_v, max_v))
    step_v = float(max(inf.get("step", 0.01), 0.001))
    return container.number_input(
        label_awam,
        min_value=min_v,
        max_value=max_v,
        value=val_def,
        step=step_v,
        format="%.4f",
    )


pred, meta = load_data()
LABELS = meta["level_risiko"]["label"]
BATAS = meta["level_risiko"]["batas"]
WARNA_LEVEL = {
    LABELS[0]: "#2ecc71",  # Hijau: Rendah
    LABELS[1]: "#f39c12",  # Oranye: Sedang
    LABELS[2]: "#e74c3c",  # Merah: Tinggi
}
pred["bulan"] = pred["month"].dt.strftime("%Y-%m")

st.title("🌾 Pantauan dan Peringatan Dini Harga Pangan")
st.write("Website ini memperkirakan kemungkinan harga suatu bahan pangan di suatu pasar naik **lebih dari 10% pada bulan berikutnya**. Hasilnya berasal dari pola data masa lalu, bukan kepastian atau harga langsung hari ini.")
with st.expander("ℹ️ Apa arti risiko dan bagaimana cara membaca website?"):
    st.markdown("""
    **Risiko** di sini berarti kemungkinan harga naik lebih dari 10% pada bulan berikutnya — bukan risiko bangkrut, kehabisan stok, atau bahaya lainnya.

    - 🟢 **Rendah:** kemungkinan kenaikan besar relatif kecil.
    - 🟠 **Sedang:** perlu diperhatikan.
    - 🔴 **Tinggi:** kemungkinan lebih besar, sebaiknya dipantau lebih dulu.

    Mulai dari **Daftar Pasar** untuk melihat lokasi dan bahan pangan yang perlu diperhatikan. Gunakan filter di sebelah kiri untuk memilih bulan, negara, dan kelompok bahan pangan. Menu peta dan tren membantu melihat gambaran lebih luas. Menu simulasi dipakai untuk mencoba skenario.

    Website memakai data historis bulanan. Hasilnya bukan kepastian dan bukan pengganti pengecekan langsung ke pasar.
    """)
st.caption(
    f"Sumber data: {meta['sumber_data']} · Model klasifikasi: {meta['model_klasifikasi']} · "
    f"Model regresi: {meta['model_regresi']} · Periode evaluasi: {meta['periode_test']}"
)

with st.sidebar:
    st.header("Atur tampilan")
    months = sorted(pred["bulan"].unique())
    bulan = st.selectbox("Pilih bulan data (perkiraan untuk bulan berikutnya)", months, index=len(months) - 1)
    negara_all = sorted(pred["countryiso3"].unique())
    negara = st.multiselect("Negara", negara_all, default=negara_all)
    kat_all = sorted(pred["category"].unique())
    kategori = st.multiselect("Kelompok bahan pangan", kat_all, default=kat_all)
    level = st.multiselect("Level risiko", LABELS, default=LABELS)
    st.markdown("---")
    st.caption(
        "Patokan lonjakan dalam proyek ini adalah kenaikan harga lebih dari 10% dibanding bulan sebelumnya. Gunakan filter untuk mempersempit daftar yang ingin dilihat."
    )

mask_base = pred["countryiso3"].isin(negara) & pred["category"].isin(kategori)
f = pred[mask_base & (pred["bulan"] == bulan) & pred["level_risiko"].isin(level)]

tab1, tab2, tab3, tab4, tab5 = st.tabs(
    ["📋 Daftar Pasar", "🗺️ Peta Pasar", "📈 Tren dari Waktu ke Waktu", "🧪 Hasil Pengujian Model", "🧮 Coba Simulasi"]
)

with tab1:
    st.subheader(f"Pasar dan bahan pangan yang perlu dipantau — {bulan}")
    st.write("Setiap baris menunjukkan satu bahan pangan di satu pasar. Daftar diurutkan dari kemungkinan kenaikan harga terbesar.")
    cols = st.columns(len(LABELS) + 1)
    cols[0].metric("Pasar-komoditas", f"{len(f):,}")
    for c, lab in zip(cols[1:], LABELS[::-1]):
        c.metric(lab, f"{int((f['level_risiko'] == lab).sum()):,}")

    show = (
        f.sort_values("prob_lonjakan", ascending=False)[
            [
                "countryiso3", "admin1", "market", "commodity", "category",
                "harga_usd", "prob_lonjakan", "level_risiko",
                "prediksi_perubahan_%", "perubahan_aktual_%", "lonjakan_aktual",
            ]
        ].rename(
            columns={
                "countryiso3": "negara",
                "admin1": "provinsi",
                "market": "pasar",
                "commodity": "komoditas",
                "category": "kategori",
                "harga_usd": "harga USD/satuan",
                "prob_lonjakan": "peluang lonjakan",
                "level_risiko": "level risiko",
                "prediksi_perubahan_%": "prediksi perubahan %",
                "perubahan_aktual_%": "perubahan aktual %",
                "lonjakan_aktual": "benar melonjak?",
            }
        )
    )
    st.dataframe(
        show,
        use_container_width=True,
        hide_index=True,
        height=480,
        column_config={
            "peluang harga naik >10%": st.column_config.ProgressColumn(
                "Peluang harga naik >10%", format="percent", min_value=0.0, max_value=1.0
            )
        },
    )
    st.download_button(
        "⬇️ Unduh daftar (CSV)",
        show.to_csv(index=False).encode("utf-8"),
        file_name=f"daftar_pantauan_{bulan}.csv",
        mime="text/csv",
    )
    st.caption(
        "Kolom 'perubahan yang tercatat' dan 'ternyata naik >10%?' adalah hasil yang sudah diketahui dari data pengujian masa lalu. "
        "Kolom ini untuk mengecek prediksi model, bukan informasi yang tersedia saat memperkirakan bulan depan."
    )

with tab2:
    st.subheader(f"Lokasi pasar yang tercatat — {bulan}")
    st.caption(
        "Warna titik menunjukkan kemungkinan harga naik lebih dari 10%: 🟢 Rendah (di bawah 10%) · 🟠 Sedang (10% sampai di bawah 30%) · 🔴 Tinggi (30% atau lebih). Ini perkiraan, bukan kepastian."
    )
    peta_df = f.dropna(subset=["latitude", "longitude"]).copy()
    if len(peta_df):
        peta_pasar = (
            peta_df.sort_values("prob_lonjakan", ascending=False)
            .drop_duplicates(subset=["countryiso3", "market"])
            .rename(columns={"latitude": "lat", "longitude": "lon"})
        )
        peta_pasar["warna"] = peta_pasar["level_risiko"].map(WARNA_LEVEL).fillna("#e74c3c")
        st.map(peta_pasar[["lat", "lon", "warna"]], color="warna", size=25000)
    else:
        st.info("Tidak ada pasar dengan koordinat valid untuk filter ini.")

    if len(f):
        rek = (
            f.groupby("countryiso3")
            .agg(
                pasar_komoditas=("market", "size"),
                risiko_tinggi=("level_risiko", lambda s: int((s == LABELS[-1]).sum())),
                risiko_sedang=("level_risiko", lambda s: int((s == LABELS[1]).sum())),
                peluang_rata2=("prob_lonjakan", "mean"),
            )
            .sort_values("risiko_tinggi", ascending=False)
        )
        st.dataframe(rek.round(3), use_container_width=True)

with tab3:
    st.subheader("Perubahan kemungkinan kenaikan dari bulan ke bulan")
    st.write("Grafik ini merangkum data yang dipilih. Gunakan untuk melihat pola umum, bukan harga satu pasar tertentu.")
    sub = pred[mask_base]
    if len(sub):
        tren = sub.groupby("bulan").agg(
            peluang_rata2=("prob_lonjakan", "mean"),
            lonjakan_aktual=("lonjakan_aktual", "mean"),
            porsi_risiko_tinggi=("level_risiko", lambda s: (s == LABELS[-1]).mean()),
        ).rename(columns={
            "peluang_rata2": "Rata-rata kemungkinan harga naik >10%",
            "lonjakan_aktual": "Bagian data yang benar-benar naik >10%",
            "porsi_risiko_tinggi": "Bagian data dengan perkiraan kemungkinan tinggi",
        })
        st.line_chart(tren)
        st.caption("Garis peluang rata-rata menunjukkan perkiraan model. Garis lonjakan aktual menunjukkan kejadian yang benar-benar tercatat pada data pengujian. Garis porsi risiko tinggi menunjukkan bagian data yang diberi tingkat kemungkinan Tinggi.")

        st.markdown("---")
        st.subheader("Lihat satu pasar dan satu bahan pangan")
        st.write("Pilih negara, pasar, dan bahan pangan untuk melihat riwayat harga serta perkiraan kemungkinan kenaikannya.")
        sc1, sc2, sc3 = st.columns(3)
        c_sel = sc1.selectbox("Pilih negara", sorted(sub["countryiso3"].unique()), key="tr_c")
        sub_c = sub[sub["countryiso3"] == c_sel]
        m_sel = sc2.selectbox("Pilih pasar", sorted(sub_c["market"].unique()), key="tr_m")
        sub_m = sub_c[sub_c["market"] == m_sel]
        k_sel = sc3.selectbox("Pilih komoditas", sorted(sub_m["commodity"].unique()), key="tr_k")
        seri = sub_m[sub_m["commodity"] == k_sel].sort_values("month").set_index("bulan")

        gc1, gc2 = st.columns(2)
        with gc1:
            st.markdown("**Harga historis (USD/satuan)**")
            st.line_chart(seri[["harga_usd"]])
        with gc2:
            st.markdown("**Peluang harga naik lebih dari 10% bulan berikutnya**")
            st.line_chart(seri[["prob_lonjakan"]])

        top = (
            sub[sub["level_risiko"] == LABELS[-1]]
            .groupby("commodity")
            .size()
            .sort_values(ascending=False)
            .head(15)
        )
        if len(top):
            st.markdown("---")
            st.write("Komoditas yang paling sering masuk level risiko tinggi:")
            st.bar_chart(top)
    else:
        st.info("Tidak ada data untuk kombinasi filter negara dan kategori ini.")

with tab4:
    st.subheader("Seberapa baik perkiraan model?")
    st.write("Bagian ini menguji kemampuan model menggunakan data masa lalu yang disisihkan untuk pengujian. Angka di sini bukan prediksi harga bulan depan.")
    st.write(f"Base rate lonjakan di data test: **{meta['base_rate_test']:.1%}**")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Kemampuan mengenali kenaikan harga lebih dari 10%**")
        st.dataframe(pd.Series(meta["metrik_klasifikasi"], name="nilai").rename(index={
            "accuracy": "Ketepatan keseluruhan",
            "precision": "Ketepatan peringatan yang diberikan",
            "recall": "Bagian kejadian kenaikan yang berhasil ditemukan",
            "F1": "Keseimbangan ketepatan dan temuan",
            "FPR": "Peringatan yang ternyata keliru",
            "ROC_AUC": "Kemampuan membedakan kondisi naik/tidak naik",
            "PR_AUC": "Kualitas menemukan kejadian kenaikan",
            "brier": "Kesalahan perkiraan peluang"
        }).round(4).to_frame(), use_container_width=True)
    with c2:
        st.markdown("**Kemampuan memperkirakan perubahan harga**")
        st.dataframe(pd.Series(meta["metrik_regresi"], name="nilai").rename(index={
            "MAE": "Rata-rata besar kesalahan perkiraan",
            "RMSE": "Kesalahan perkiraan (lebih sensitif pada selisih besar)",
            "R2": "Seberapa baik model menjelaskan perubahan harga"
        }).round(4).to_frame(), use_container_width=True)
    st.markdown("**Perkembangan performa klasifikasi**")
    st.dataframe(pd.DataFrame(meta["perkembangan_klasifikasi"]), use_container_width=True, hide_index=True)
    st.markdown("**Level risiko**")
    st.dataframe(pd.DataFrame(meta["tabel_level_risiko"]), use_container_width=True, hide_index=True)
    st.info("Tidak ada satu angka yang menjelaskan kualitas model secara keseluruhan. Model bisa memberi peringatan yang ternyata tidak terjadi, atau gagal memberi peringatan sebelum harga naik. Gunakan hasilnya sebagai petunjuk awal, bukan keputusan otomatis.")

with tab5:
    st.subheader("Coba skenario kondisi harga")
    st.write("Menu ini menjawab pertanyaan: jika negara, kelompok bahan pangan, dan indikator kondisi harga diatur seperti ini, berapa kemungkinan harga naik lebih dari 10% bulan berikutnya?")
    st.info("Cara termudah: pilih negara, kelompok bahan pangan, dan bulan. Biarkan indikator lainnya pada nilai awal, lalu tekan **Hitung Risiko**. Nilai awal berasal dari nilai tengah data historis saat model dilatih.")
    mdl = load_model()
    if mdl is None:
        st.warning("File model_simulasi.joblib tidak ditemukan di folder aplikasi.")
    else:
        st.caption(
            f"Model yang digunakan: **{mdl['nama']}**. Simulasi ini bersifat umum dan tidak memilih satu pasar atau satu nama bahan pangan secara spesifik. "
            "Hasilnya bergantung pada indikator kondisi harga yang dimasukkan."
        )
        FITUR_UTAMA = {"mom_1", "d_lag_6", "dev_roll_6", "roll_std_3", "peer_spike_share", "peer_mom1"}
        st.caption("Kalau belum memahami indikator teknis, jangan ubah nilainya. Biarkan nilai awal agar simulasi memakai gambaran tengah dari data historis.")
        with st.form("simulasi"):
            c1, c2, c3 = st.columns(3)
            ctry = c1.selectbox("Negara", mdl["opsi_kategori"]["countryiso3"])
            cat = c2.selectbox("Kategori", mdl["opsi_kategori"]["category"])
            bln = c3.selectbox("Bulan yang ingin dicoba", list(range(1, 13)), index=5,
                                format_func=lambda x: ["Januari","Februari","Maret","April","Mei","Juni","Juli","Agustus","September","Oktober","November","Desember"][x-1])

            vals = {}
            if any(f_ in mdl["info_fitur"] for f_ in ("month_sin", "month_cos")):
                vals["month_sin"] = float(np.sin(2 * np.pi * bln / 12))
                vals["month_cos"] = float(np.cos(2 * np.pi * bln / 12))

            # Semua indikator memakai nilai tengah historis secara otomatis.
            for feat, inf in mdl["info_fitur"].items():
                if feat not in ("month_sin", "month_cos"):
                    vals[feat] = float(inf["default"])

            with st.expander("Pengaturan indikator tambahan (opsional — hanya ubah jika tahu nilainya)"):
                st.caption("Nilai di bawah adalah indikator olahan model, bukan harga dalam rupiah atau USD. Jika tidak punya data pendukung, biarkan nilai awal.")
                for feat, inf in mdl["info_fitur"].items():
                    if feat in ("month_sin", "month_cos"):
                        continue
                    vals[feat] = render_sim_input(st, feat, inf)

            submit = st.form_submit_button("Hitung perkiraan", type="primary")

        if submit:
            row = pd.DataFrame([{**vals, "countryiso3": ctry, "category": cat}])
            raw = mdl["model"].predict_proba(row[mdl["fitur_numerik"] + mdl["fitur_kategori"]])[:, 1]
            p = float(mdl["kalibrator"].predict_proba(logit(raw))[:, 1][0])
            lab = level_of(p, mdl["level"]["batas"], mdl["level"]["label"])
            chg = float(np.exp(mdl["regresi"].predict(row[mdl["fitur_regresi"]].fillna(0))[0]) - 1) * 100

            m1, m2, m3 = st.columns(3)
            m1.metric("Kemungkinan harga naik >10%", f"{p:.1%}")
            m2.metric("Tingkat kemungkinan", lab)
            m3.metric("Perkiraan perubahan harga", f"{chg:+.1f}%")
            st.caption("Contoh: peluang 25% berarti model memperkirakan kemungkinan kenaikan lebih dari 10% sebesar 25% untuk pola masukan ini. Bukan jaminan.")
            st.warning("Jika indikator tambahan dibiarkan pada nilai awal, hasil menggambarkan kondisi tengah historis, bukan kondisi pasar nyata saat ini.")
            if p >= mdl["ambang"]:
                st.error("Alarm: kondisi ini melewati ambang peringatan model.")
            else:
                st.success("Di bawah ambang peringatan model.")

with st.expander("⚠️ Batasan aplikasi — hal yang perlu diketahui"):
    st.markdown("""
    1. **Bukan data langsung:** data berasal dari catatan harga historis bulanan, bukan harga pasar saat ini.
    2. **Bukan kepastian:** peluang adalah perkiraan model. Harga sebenarnya bisa berbeda.
    3. **Cakupan terbatas:** hanya negara, pasar, dan kelompok bahan pangan yang tersedia dalam data yang dapat ditampilkan. Tidak semua pasar memiliki titik lokasi di peta.
    4. **Definisi lonjakan:** proyek ini menghitung lonjakan jika harga naik lebih dari 10% dibanding bulan sebelumnya.
    5. **Simulasi bersifat umum:** simulasi tidak memilih pasar atau nama bahan pangan tertentu. Nilai awal indikator menggunakan nilai tengah historis.
    6. **Bisa ada alarm keliru atau kejadian terlewat:** model dapat memberi peringatan meskipun harga tidak melonjak, atau tidak memberi peringatan sebelum harga naik.
    7. **Tidak otomatis diperbarui:** data dan model harus diperbarui oleh pengelola agar mencakup periode terbaru.
    8. **Jangan jadi satu-satunya dasar keputusan:** cek juga kondisi pasar, pasokan, cuaca, distribusi, dan sumber resmi.
    """)

with st.expander("ℹ️ Tentang aplikasi"):
    st.markdown(
         "Aplikasi ini menggunakan data harga pangan historis dari World Food Programme (WFP) untuk memperkirakan kemungkinan kenaikan harga lebih dari 10% pada bulan berikutnya. Website menyediakan daftar pasar dan bahan pangan, peta lokasi, ringkasan tren, hasil pengujian model, dan simulasi. Aplikasi bukan sumber harga terkini dan hasilnya bukan kepastian. Gunakan sebagai petunjuk awal lalu periksa kembali kondisi lapangan."
    )