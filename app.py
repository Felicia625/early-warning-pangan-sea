"""Website Sistem Peringatan Dini Lonjakan Harga Pangan Asia Tenggara (Streamlit).
Jalankan lokal:  streamlit run app.py   (dari dalam folder deploy/)
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from scipy.stats import rankdata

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


def _get_first(mapping, *keys, default=None):
    for key in keys:
        if key in mapping and mapping[key] is not None:
            return mapping[key]
    return default


def _unwrap_model_entry(entry):
    """Mendukung anggota ensemble berupa estimator atau (estimator, daftar_fitur)."""
    if isinstance(entry, tuple) and len(entry) == 2:
        model, features = entry
        if isinstance(features, (list, tuple, np.ndarray)):
            return model, list(features)
    return entry, None


def _rank_against_reference(value, reference):
    """Meniru rankdata(s) / len(s) notebook untuk satu data simulasi."""
    ref = np.asarray(reference, dtype=float).reshape(-1)
    ref = ref[np.isfinite(ref)]
    val = float(np.asarray(value, dtype=float).reshape(-1)[0])
    if len(ref) == 0:
        return val
    combined = np.append(ref, val)
    return float(rankdata(combined, method="average")[-1] / len(combined))


def predict_probability(mdl, row):
    """Prediksi klasifikasi untuk model tunggal maupun ensemble."""
    models = _get_first(mdl, "model", "model_klasifikasi")
    if models is None:
        raise KeyError("Model klasifikasi tidak ditemukan di model_simulasi.joblib")

    numeric = list(_get_first(mdl, "fitur_numerik", "fitur_num", default=[]))
    categorical = list(_get_first(mdl, "fitur_kategori", "fitur_cat", default=[]))
    feature_cols = list(dict.fromkeys(numeric + categorical))
    if not feature_cols:
        raise KeyError("Daftar fitur klasifikasi tidak ditemukan di model_simulasi.joblib")
    X = row.reindex(columns=feature_cols)

    if isinstance(models, dict):
        raw_by_member = {}
        for name, entry in models.items():
            estimator, own_features = _unwrap_model_entry(entry)
            X_member = row.reindex(columns=own_features) if own_features else X
            raw_by_member[name] = float(estimator.predict_proba(X_member)[:, 1][0])

        # Ensemble notebook menggunakan rata-rata rank-normalized probability.
        references = _get_first(
            mdl,
            "referensi_skor_ensemble",
            "referensi_skor_per_model",
            "referensi_skor_model",
            "reference_scores",
        )
        if isinstance(references, dict) and all(name in references for name in raw_by_member):
            score = float(np.mean([
                _rank_against_reference(raw_by_member[name], references[name])
                for name in raw_by_member
            ]))
            rank_fallback = False
        elif references is not None and not isinstance(references, dict):
            # Dukungan untuk ekspor yang menyimpan referensi skor gabungan saja.
            score = _rank_against_reference(np.mean(list(raw_by_member.values())), references)
            rank_fallback = False
        else:
            # Fallback kompatibilitas: rata-rata probabilitas anggota jika file ekspor
            # tidak menyertakan skor referensi untuk normalisasi peringkat.
            score = float(np.mean(list(raw_by_member.values())))
            rank_fallback = True
    else:
        score = float(models.predict_proba(X)[:, 1][0])
        rank_fallback = False

    calibrator = _get_first(mdl, "kalibrator", "kalibrator_platt", "platt")
    if calibrator is None:
        raise KeyError("Kalibrator Platt tidak ditemukan di model_simulasi.joblib")
    probability = float(calibrator.predict_proba(logit([score]))[:, 1][0])
    return probability, rank_fallback


def predict_regression(mdl, row):
    """Prediksi perubahan log harga, mendukung regresi tunggal maupun ensemble."""
    regressors = _get_first(mdl, "regresi", "model_regresi")
    feature_map = _get_first(mdl, "fitur_regresi", "fitur_regresi_per_model", "fitur_reg")
    if regressors is None:
        raise KeyError("Model regresi tidak ditemukan di model_simulasi.joblib")

    predictions = []
    if isinstance(regressors, dict):
        for name, entry in regressors.items():
            estimator, own_features = _unwrap_model_entry(entry)
            if own_features is None and isinstance(feature_map, dict):
                own_features = feature_map.get(name)
            if own_features is None:
                raise KeyError(f"Daftar fitur regresi untuk anggota '{name}' tidak ditemukan")
            X_member = row.reindex(columns=list(own_features)).fillna(0)
            predictions.append(float(np.asarray(estimator.predict(X_member)).reshape(-1)[0]))
    else:
        if feature_map is None or isinstance(feature_map, dict):
            raise KeyError("Daftar fitur regresi tidak sesuai dengan model regresi tunggal")
        X_reg = row.reindex(columns=list(feature_map)).fillna(0)
        predictions.append(float(np.asarray(regressors.predict(X_reg)).reshape(-1)[0]))

    return float(np.mean(predictions))


def get_level_config(mdl):
    level = _get_first(mdl, "level", "level_risiko")
    if isinstance(level, dict) and "batas" in level and "label" in level:
        return list(level["batas"]), list(level["label"])
    if isinstance(level, dict):
        # Format alternatif: {nama_level: (batas_bawah, batas_atas)}.
        items = sorted(level.items(), key=lambda item: item[1][0])
        labels = [item[0] for item in items]
        bounds = [items[0][1][0]] + [item[1][1] for item in items]
        return bounds, labels
    raise KeyError("Pengaturan level risiko tidak ditemukan di model_simulasi.joblib")


def get_alarm_threshold(mdl, category):
    threshold = _get_first(mdl, "ambang", "threshold")
    if threshold is None:
        return None
    if not isinstance(threshold, dict):
        return float(threshold)

    per_category = bool(_get_first(mdl, "ambang_per_kategori", default=True))
    if not per_category:
        return float(threshold.get("satu", next(iter(threshold.values()))))
    key = "veg" if category == "vegetables and fruits" else "lain"
    return float(threshold.get(key, threshold.get("satu", next(iter(threshold.values())))))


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

# Nama yang lebih mudah dibaca di tampilan website.
NAMA_NEGARA = {
    "IDN": "Indonesia",
    "KHM": "Kamboja",
    "LAO": "Laos",
    "MMR": "Myanmar",
    "PHL": "Filipina",
    "TLS": "Timor-Leste",
}
NAMA_KATEGORI = {
    "cereals and tubers": "Beras, gandum, dan umbi-umbian",
    "meat, fish and eggs": "Daging, ikan, dan telur",
    "milk and dairy": "Susu dan olahannya",
    "miscellaneous food": "Bahan pangan lainnya",
    "oil and fats": "Minyak dan lemak",
    "pulses and nuts": "Kacang-kacangan",
    "vegetables and fruits": "Sayuran dan buah-buahan",
}
NAMA_LEVEL = {
    LABELS[0]: "Rendah",
    LABELS[1]: "Sedang",
    LABELS[2]: "Tinggi",
}
pred["bulan"] = pred["month"].dt.strftime("%Y-%m")

st.title("🌾 Pantauan Harga Pangan")
st.write(
    "Website ini membantu melihat pasar dan bahan pangan yang **berpeluang mengalami kenaikan harga lebih dari 10% pada bulan berikutnya**. "
    "Hasilnya dihitung oleh model berdasarkan pola harga pada data sebelumnya. "
    "Jadi, angka yang muncul adalah perkiraan, bukan kepastian dan bukan harga pasar hari ini."
)
with st.expander("ℹ️ Cara membaca website ini"):
    st.markdown("""
    **Apa maksud 'peluang harga naik'?**

    Angka peluang menunjukkan seberapa besar kemungkinan harga naik **lebih dari 10% pada bulan berikutnya**, menurut model.
    Contohnya, peluang 30% berarti model memperkirakan kemungkinan kenaikan tersebut sebesar 30%. Angka itu **bukan berarti harga barang naik 30%**.

    **Arti warna dan tingkat kemungkinan:**
    - 🟢 **Rendah:** kemungkinan harga naik lebih dari 10% masih kecil.
    - 🟠 **Sedang:** kemungkinan tersebut perlu mulai diperhatikan.
    - 🔴 **Tinggi:** kemungkinan tersebut lebih besar dan sebaiknya dipantau.

    **Mulai menggunakan website:**
    1. Buka **Daftar Pasar** untuk melihat bahan pangan yang perlu diperhatikan.
    2. Gunakan pilihan di sebelah kiri untuk memilih bulan, negara, dan jenis bahan pangan.
    3. Buka **Peta Lokasi Pasar** untuk melihat pasar yang memiliki data lokasi.
    4. Buka **Perubahan dari Bulan ke Bulan** untuk melihat pola perkiraan dan perubahan harga.
    5. Buka **Coba Simulasi Harga** untuk mencoba beberapa kondisi.

    Website ini memakai data harga dari bulan-bulan sebelumnya. Hasilnya dapat berbeda dari keadaan pasar sebenarnya. Karena itu, periksa juga informasi harga terbaru.
    """)
st.caption(
    f"Sumber data: {meta['sumber_data']} · Model: {meta['model_klasifikasi']} · "
    f"Periode data pengujian: {meta['periode_test']}"
)

with st.sidebar:
    st.header("Pilih data yang ingin dilihat")
    months = sorted(pred["bulan"].unique())
    bulan = st.selectbox("Pilih bulan data", months, index=len(months) - 1)
    negara_all = sorted(pred["countryiso3"].unique())
    negara = st.multiselect("Negara", negara_all, default=negara_all, format_func=lambda x: NAMA_NEGARA.get(x, x))
    kat_all = sorted(pred["category"].unique())
    kategori = st.multiselect("Jenis bahan pangan", kat_all, default=kat_all, format_func=lambda x: NAMA_KATEGORI.get(x, x))
    level = st.multiselect("Tingkat kemungkinan", LABELS, default=LABELS, format_func=lambda x: NAMA_LEVEL.get(x, x))
    st.markdown("---")
    st.caption(
        "Dalam proyek ini, harga disebut melonjak jika naik lebih dari 10% dibanding bulan sebelumnya. Gunakan pilihan di atas untuk menyaring data yang ingin dilihat."
    )

mask_base = pred["countryiso3"].isin(negara) & pred["category"].isin(kategori)
f = pred[mask_base & (pred["bulan"] == bulan) & pred["level_risiko"].isin(level)]

tab1, tab2, tab3, tab4, tab5 = st.tabs(
    ["📋 Daftar Pasar", "🗺️ Peta Lokasi Pasar", "📈 Perubahan dari Bulan ke Bulan", "🧪 Cek Hasil Model", "🧮 Coba Simulasi Harga"]
)

with tab1:
    st.subheader(f"Pasar dan bahan pangan yang perlu diperhatikan — {bulan}")
    st.write("Setiap baris berisi satu jenis bahan pangan di satu pasar. Daftar diurutkan dari peluang kenaikan harga paling besar.")
    cols = st.columns(len(LABELS) + 1)
    cols[0].metric("Data pasar dan bahan pangan", f"{len(f):,}")
    for c, lab in zip(cols[1:], LABELS[::-1]):
        c.metric(f"Kemungkinan {NAMA_LEVEL.get(lab, lab)}", f"{int((f['level_risiko'] == lab).sum()):,}")

    show = (
        f.sort_values("prob_lonjakan", ascending=False)[
            [
                "countryiso3", "admin1", "market", "commodity", "category",
                "harga_usd", "prob_lonjakan", "level_risiko",
                "prediksi_perubahan_%", "perubahan_aktual_%", "lonjakan_aktual",
            ]
        ].rename(
            columns={
                "countryiso3": "Negara",
                "admin1": "Provinsi/wilayah",
                "market": "Nama pasar",
                "commodity": "Bahan pangan",
                "category": "Jenis bahan pangan",
                "harga_usd": "Harga (USD per satuan)",
                "prob_lonjakan": "Peluang Harga Naik Lebih dari 10%",
                "level_risiko": "Tingkat kemungkinan",
                "prediksi_perubahan_%": "Perkiraan perubahan harga (%)",
                "perubahan_aktual_%": "Perubahan harga yang tercatat (%)",
                "lonjakan_aktual": "Apakah harga benar-benar naik lebih dari 10%?",
            }
        )
    )
    show["Negara"] = show["Negara"].map(lambda x: NAMA_NEGARA.get(x, x))
    show["Jenis bahan pangan"] = show["Jenis bahan pangan"].map(lambda x: NAMA_KATEGORI.get(x, x))
    show["Tingkat kemungkinan"] = show["Tingkat kemungkinan"].map(lambda x: NAMA_LEVEL.get(x, x))
    show["Apakah harga benar-benar naik lebih dari 10%?"] = show["Apakah harga benar-benar naik lebih dari 10%?"].map(
        {1: "Ya", 0: "Tidak", True: "Ya", False: "Tidak"}
    ).fillna("Belum diketahui")
    st.dataframe(
        show,
        use_container_width=True,
        hide_index=True,
        height=480,
        column_config={
            "Peluang Harga Naik Lebih dari 10%": st.column_config.ProgressColumn(
                "Peluang Harga Naik Lebih dari 10%", format="percent", min_value=0.0, max_value=1.0,
                help="Kemungkinan harga naik lebih dari 10% pada bulan berikutnya menurut model. Ini bukan persentase kenaikan harga."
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
        "Dua kolom terakhir menunjukkan perubahan harga yang benar-benar tercatat pada data pengujian. Informasi ini dipakai untuk membandingkan hasil model dengan kejadian sebenarnya. Jadi, kolom tersebut bukan informasi yang sudah diketahui saat model membuat perkiraan."
    )

with tab2:
    st.subheader(f"Pasar yang memiliki data lokasi — {bulan}")
    st.caption(
        "Setiap titik mewakili lokasi pasar yang memiliki data. Warna menunjukkan peluang harga naik lebih dari 10%: 🟢 Hijau = rendah · 🟠 Oranye = sedang · 🔴 Merah = tinggi. Warna adalah hasil perkiraan model, bukan kepastian bahwa harga akan naik."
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
        st.info("Belum ada lokasi pasar yang dapat ditampilkan untuk pilihan data ini. Mungkin data pasar belum tersedia atau lokasi pasarnya belum tercatat.")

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
        rek = rek.rename(columns={
            "pasar_komoditas": "Jumlah data pasar dan bahan pangan",
            "risiko_tinggi": "Jumlah dengan kemungkinan tinggi",
            "risiko_sedang": "Jumlah dengan kemungkinan sedang",
            "peluang_rata2": "Rata-rata peluang harga naik lebih dari 10%",
        })
        rek.index = [NAMA_NEGARA.get(x, x) for x in rek.index]
        st.markdown("**Ringkasan per negara**")
        st.dataframe(rek.round(3), use_container_width=True)

with tab3:
    st.subheader("Perubahan perkiraan dari bulan ke bulan")
    st.write("Grafik ini menunjukkan perubahan hasil perkiraan dan catatan kenaikan harga dari waktu ke waktu. Grafiknya memberi gambaran umum, bukan kondisi satu pasar saja.")
    sub = pred[mask_base]
    if len(sub):
        tren = sub.groupby("bulan").agg(
            peluang_rata2=("prob_lonjakan", "mean"),
            lonjakan_aktual=("lonjakan_aktual", "mean"),
            porsi_risiko_tinggi=("level_risiko", lambda s: (s == LABELS[-1]).mean()),
        ).rename(columns={
            "peluang_rata2": "Rata-rata peluang harga naik lebih dari 10%",
            "lonjakan_aktual": "Bagian data yang benar-benar naik lebih dari 10%",
            "porsi_risiko_tinggi": "Bagian data dengan kemungkinan tinggi",
        })
        st.line_chart(tren)
        st.caption("Garis pertama menunjukkan rata-rata peluang menurut model. Garis kedua menunjukkan bagian data yang benar-benar mengalami kenaikan lebih dari 10%. Garis ketiga menunjukkan bagian data yang masuk kelompok kemungkinan tinggi.")

        st.markdown("---")
        st.subheader("Lihat riwayat satu pasar")
        st.write("Pilih negara, pasar, dan bahan pangan untuk melihat perubahan harga serta peluang kenaikannya.")
        sc1, sc2, sc3 = st.columns(3)
        c_sel = sc1.selectbox("Pilih negara", sorted(sub["countryiso3"].unique()), key="tr_c", format_func=lambda x: NAMA_NEGARA.get(x, x))
        sub_c = sub[sub["countryiso3"] == c_sel]
        m_sel = sc2.selectbox("Pilih pasar", sorted(sub_c["market"].unique()), key="tr_m")
        sub_m = sub_c[sub_c["market"] == m_sel]
        k_sel = sc3.selectbox("Pilih bahan pangan", sorted(sub_m["commodity"].unique()), key="tr_k")
        seri = sub_m[sub_m["commodity"] == k_sel].sort_values("month").set_index("bulan")

        gc1, gc2 = st.columns(2)
        with gc1:
            st.markdown("**Catatan harga sebelumnya (USD per satuan)**")
            st.line_chart(seri[["harga_usd"]])
        with gc2:
            st.markdown("**Peluang harga naik lebih dari 10% pada bulan berikutnya**")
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
            st.write("Bahan pangan yang paling sering masuk kelompok kemungkinan tinggi:")
            st.bar_chart(top)
    else:
        st.info("Tidak ada data untuk kombinasi filter negara dan kategori ini.")

with tab4:
    st.subheader("Seberapa tepat hasil perkiraan model?")
    st.write("Di bagian ini, hasil perkiraan model dibandingkan dengan catatan harga yang sebenarnya. Tujuannya untuk melihat seberapa sering model memberikan perkiraan yang sesuai. Angka di sini berasal dari data pengujian, bukan perkiraan baru untuk bulan depan.")
    st.write(f"Bagian data pengujian yang benar-benar mengalami kenaikan lebih dari 10%: **{meta['base_rate_test']:.1%}**")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Apakah model berhasil memberi peringatan?**")
        st.dataframe(pd.Series(meta["metrik_klasifikasi"], name="nilai").rename(index={
            "accuracy": "Seberapa sering hasil model benar",
            "precision": "Dari semua peringatan, berapa yang benar",
            "recall": "Dari semua kenaikan, berapa yang berhasil ditemukan",
            "F1": "Gabungan ketepatan peringatan dan kenaikan yang ditemukan",
            "FPR": "Bagian peringatan yang ternyata keliru",
            "ROC_AUC": "Kemampuan membedakan kondisi naik dan tidak naik",
            "PR_AUC": "Ukuran kemampuan menemukan kenaikan harga",
            "brier": "Seberapa jauh perkiraan peluang meleset"
        }).round(4).to_frame(), use_container_width=True)
    with c2:
        st.markdown("**Seberapa dekat perkiraan perubahan harga dengan catatan sebenarnya?**")
        st.dataframe(pd.Series(meta["metrik_regresi"], name="nilai").rename(index={
            "MAE": "Rata-rata selisih perkiraan dengan catatan sebenarnya",
            "RMSE": "Ukuran kesalahan yang memberi perhatian lebih pada selisih besar",
            "R2": "Seberapa baik model mengikuti perubahan harga dalam data"
        }).round(4).to_frame(), use_container_width=True)
    st.markdown("**Hasil pengujian model berdasarkan kelompok data**")
    st.dataframe(pd.DataFrame(meta["perkembangan_klasifikasi"]), use_container_width=True, hide_index=True)
    st.markdown("**Batas untuk menentukan tingkat kemungkinan**")
    st.dataframe(pd.DataFrame(meta["tabel_level_risiko"]), use_container_width=True, hide_index=True)
    st.info("Tidak ada satu angka yang bisa menjelaskan kemampuan model secara keseluruhan. Model bisa memberi peringatan padahal harga tidak naik, atau tidak memberi peringatan padahal harga naik. Jadi, hasil ini sebaiknya dipakai sebagai petunjuk awal saja.")

with tab5:
    st.subheader("Coba Simulasi Harga")
    st.write("Pada menu ini, pengguna dapat mencoba beberapa pilihan untuk melihat peluang harga naik lebih dari 10% pada bulan berikutnya menurut model.")
    st.info("Cara menggunakan simulasi: pilih negara, jenis bahan pangan, dan bulan. Jika belum memahami bagian pengaturan tambahan, biarkan nilainya seperti semula. Setelah itu, tekan **Hitung Perkiraan**.")
    mdl = load_model()
    if mdl is None:
        st.warning("File model_simulasi.joblib tidak ditemukan di folder aplikasi.")
    else:
        nama_model = _get_first(mdl, "nama", "model_utama", "bentuk", default="model klasifikasi")
        nama_regresi = _get_first(mdl, "nama_regresi", "bentuk_regresi", default="model regresi")
        st.caption(
            f"Model klasifikasi: **{nama_model}**. Model regresi: **{nama_regresi}**. "
            "Simulasi ini memberi gambaran umum dan tidak mewakili satu pasar tertentu."
        )
        FITUR_UTAMA = {"mom_1", "d_lag_6", "dev_roll_6", "roll_std_3", "peer_spike_share", "peer_mom1"}
        st.caption("Pengaturan tambahan tidak wajib diubah. Nilai awalnya sudah diisi otomatis berdasarkan data yang digunakan saat model dibuat.")
        with st.form("simulasi"):
            c1, c2, c3 = st.columns(3)
            ctry = c1.selectbox(
                "Negara", mdl["opsi_kategori"]["countryiso3"],
                format_func=lambda x: NAMA_NEGARA.get(x, x)
            )
            cat = c2.selectbox(
                "Jenis bahan pangan", mdl["opsi_kategori"]["category"],
                format_func=lambda x: NAMA_KATEGORI.get(x, x)
            )
            bln = c3.selectbox(
                "Bulan yang ingin dicoba", list(range(1, 13)), index=5,
                format_func=lambda x: ["Januari", "Februari", "Maret", "April", "Mei", "Juni", "Juli", "Agustus", "September", "Oktober", "November", "Desember"][x - 1]
            )

            vals = {}
            info_fitur = mdl.get("info_fitur", {})
            if any(feat in info_fitur for feat in ("month_sin", "month_cos")):
                vals["month_sin"] = float(np.sin(2 * np.pi * bln / 12))
                vals["month_cos"] = float(np.cos(2 * np.pi * bln / 12))

            for feat, inf in info_fitur.items():
                if feat not in ("month_sin", "month_cos"):
                    vals[feat] = float(inf["default"])

            with st.expander("Pengaturan tambahan (opsional)"):
                st.caption("Bagian ini berisi angka yang digunakan model untuk membaca pola perubahan harga. Angka-angka tersebut bukan harga dalam rupiah atau USD. Jika belum mengetahui nilai yang sesuai, biarkan nilainya seperti semula.")
                for feat, inf in info_fitur.items():
                    if feat in ("month_sin", "month_cos"):
                        continue
                    vals[feat] = render_sim_input(st, feat, inf)

            submit = st.form_submit_button("Hitung perkiraan", type="primary")

        if submit:
            row = pd.DataFrame([{**vals, "countryiso3": ctry, "category": cat}])
            try:
                p, rank_fallback = predict_probability(mdl, row)
                batas_level, label_level = get_level_config(mdl)
                lab = level_of(p, batas_level, label_level)
                pred_log_change = predict_regression(mdl, row)
                chg = float(np.expm1(pred_log_change) * 100)

                m1, m2, m3 = st.columns(3)
                m1.metric("Peluang Harga Naik Lebih dari 10%", f"{p:.1%}", help="Ini adalah peluang harga naik lebih dari 10%, bukan besarnya kenaikan harga.")
                m2.metric("Kelompok kemungkinan", NAMA_LEVEL.get(lab, lab))
                m3.metric("Perkiraan perubahan harga (%)", f"{chg:+.1f}%", help="Ini perkiraan besarnya perubahan harga. Angka ini berbeda dari peluang kenaikan harga.")
                st.caption(f"Peluang {p:.1%} berarti menurut model, kemungkinan harga naik lebih dari 10% pada bulan berikutnya adalah {p:.1%}. Ini bukan berarti harga akan naik sebesar {p:.1f}%. Angka pada bagian Perkiraan perubahan harga (%) menunjukkan perkiraan besarnya perubahan harga, bukan peluang kenaikan.")
                st.warning("Karena angka pada bagian tambahan memakai nilai awal, hasil ini hanya gambaran berdasarkan pola data lama. Hasilnya belum tentu sama dengan keadaan pasar sekarang.")
                if rank_fallback:
                    st.warning("Catatan teknis: file model ensemble tidak menyertakan skor referensi untuk normalisasi peringkat. Simulasi memakai rata-rata probabilitas anggota ensemble sebagai fallback. Untuk menyamakan persis dengan notebook, jalankan ulang ekspor model dengan referensi skor ensemble.")

                ambang = get_alarm_threshold(mdl, cat)
                if ambang is not None:
                    if isinstance(mdl.get("ambang"), dict):
                        label_ambang = f"{ambang:.3f}"
                        st.caption(f"Batas alarm yang digunakan untuk kategori ini: {label_ambang}")
                    if p >= ambang:
                        st.error("Hasil ini melewati batas yang ditetapkan model untuk memberi peringatan.")
                    else:
                        st.success("Hasil ini masih di bawah batas peringatan model.")
            except Exception as exc:
                st.error(f"Simulasi belum bisa dijalankan karena format model tidak cocok: {exc}")
                st.info("Pastikan Cell 24.1 di notebook sudah berhasil dijalankan dan file model_simulasi.joblib di folder deploy berasal dari ekspor terbaru.")

with st.expander("⚠️ Hal yang perlu diketahui sebelum menggunakan website"):
    st.markdown("""
    1. **Bukan harga terbaru:** website memakai catatan harga dari bulan-bulan sebelumnya, bukan harga pasar hari ini.
    2. **Hasilnya belum tentu benar:** model hanya memberikan perkiraan. Harga sebenarnya bisa berbeda.
    3. **Data yang tersedia terbatas:** tidak semua negara, pasar, dan bahan pangan memiliki catatan lengkap.
    4. **Tidak semua pasar muncul di peta:** pasar hanya bisa ditampilkan jika data lokasinya tersedia.
    5. **Arti kenaikan harga:** dalam proyek ini, harga disebut melonjak jika naik lebih dari 10% dibanding bulan sebelumnya.
    6. **Simulasi hanya gambaran umum:** hasil simulasi tidak mewakili satu pasar atau satu bahan pangan tertentu secara langsung.
    7. **Data tidak diperbarui otomatis:** data dan model perlu diperbarui oleh pengelola agar mencakup catatan terbaru.
    8. **Jangan jadikan satu-satunya patokan:** cek juga harga di pasar, kondisi pasokan, cuaca, distribusi, dan informasi resmi lainnya.
    """)

with st.expander("ℹ️ Tentang aplikasi"):
    st.markdown(
         "Website ini dibuat untuk membantu melihat pasar dan bahan pangan yang berpeluang mengalami kenaikan harga di beberapa negara Asia Tenggara. Data yang digunakan berasal dari World Food Programme (WFP). Di website ini, pengguna bisa melihat daftar pasar, lokasi pasar di peta, perubahan harga dari waktu ke waktu, hasil pengujian model, dan mencoba simulasi. Hasilnya hanya gambaran awal, bukan kepastian atau pengganti pengecekan harga langsung di pasar."
    )