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
st.set_page_config(page_title="Early Warning Harga Pangan SEA", page_icon="🌾", layout="wide")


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


def render_sim_input(container, feat, inf):
    """Render input simulasi dengan batas nilai yang aman agar input tetap valid."""
    if feat in ("is_imputed", "is_outlier", "drop_now"):
        return float(container.checkbox(inf["label"], value=bool(round(inf["default"]))))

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
        inf["label"],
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

st.title("🌾 Sistem Peringatan Dini Lonjakan Harga Pangan – Asia Tenggara")
st.caption(
    f"Sumber data: {meta['sumber_data']} · Model klasifikasi: {meta['model_klasifikasi']} · "
    f"Model regresi: {meta['model_regresi']} · Periode evaluasi: {meta['periode_test']}"
)

with st.sidebar:
    st.header("Filter")
    months = sorted(pred["bulan"].unique())
    bulan = st.selectbox("Bulan data (risiko untuk bulan berikutnya)", months, index=len(months) - 1)
    negara_all = sorted(pred["countryiso3"].unique())
    negara = st.multiselect("Negara", negara_all, default=negara_all)
    kat_all = sorted(pred["category"].unique())
    kategori = st.multiselect("Kategori komoditas", kat_all, default=kat_all)
    level = st.multiselect("Level risiko", LABELS, default=LABELS)
    st.markdown("---")
    st.caption(
        "**Lonjakan** = harga bulan depan naik lebih dari 10%. "
        "Peluang lonjakan sudah dikalibrasi (Platt), sehingga 0,30 berarti sekitar 30% kasus serupa benar-benar melonjak."
    )

mask_base = pred["countryiso3"].isin(negara) & pred["category"].isin(kategori)
f = pred[mask_base & (pred["bulan"] == bulan) & pred["level_risiko"].isin(level)]

tab1, tab2, tab3, tab4, tab5 = st.tabs(
    ["📋 Daftar Pantauan", "🗺️ Peta Risiko", "📈 Tren", "✅ Kinerja Model", "🧮 Simulasi"]
)

with tab1:
    st.subheader(f"Daftar pantauan bulan {bulan}")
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
            "peluang lonjakan": st.column_config.ProgressColumn(
                "peluang lonjakan", format="%.2f", min_value=0.0, max_value=1.0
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
        "Kolom 'perubahan aktual' dan 'benar melonjak?' tersedia karena ini data evaluasi (test); "
        "pada pemakaian nyata kolom tersebut belum diketahui."
    )

with tab2:
    st.subheader(f"Peta risiko pasar per level — {bulan}")
    st.caption(
        "Warna titik menunjukkan risiko tertinggi di masing-masing pasar: "
        "🟢 Rendah (<10%) · 🟠 Sedang (10–30%) · 🔴 Tinggi (≥30%)."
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
    st.subheader("Tren bulanan pada periode evaluasi")
    sub = pred[mask_base]
    if len(sub):
        tren = sub.groupby("bulan").agg(
            peluang_rata2=("prob_lonjakan", "mean"),
            lonjakan_aktual=("lonjakan_aktual", "mean"),
            porsi_risiko_tinggi=("level_risiko", lambda s: (s == LABELS[-1]).mean()),
        )
        st.line_chart(tren)
        st.caption("Jika model terkalibrasi baik, garis peluang rata-rata dan garis lonjakan aktual akan berdekatan.")

        st.markdown("---")
        st.subheader("Riwayat harga & skor risiko satu pasar-komoditas")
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
            st.markdown("**Skor peluang lonjakan bulan depan**")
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
    st.subheader("Kinerja model pada data test")
    st.write(f"Base rate lonjakan di data test: **{meta['base_rate_test']:.1%}**")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Klasifikasi lonjakan > 10%**")
        st.dataframe(pd.Series(meta["metrik_klasifikasi"], name="nilai").round(4).to_frame(), use_container_width=True)
    with c2:
        st.markdown("**Regresi perubahan harga**")
        st.dataframe(pd.Series(meta["metrik_regresi"], name="nilai").round(4).to_frame(), use_container_width=True)
    st.markdown("**Perkembangan performa klasifikasi**")
    st.dataframe(pd.DataFrame(meta["perkembangan_klasifikasi"]), use_container_width=True, hide_index=True)
    st.markdown("**Level risiko**")
    st.dataframe(pd.DataFrame(meta["tabel_level_risiko"]), use_container_width=True, hide_index=True)
    st.info(
        "PR-AUC dipakai sebagai metrik utama karena lonjakan jarang terjadi. "
        "Accuracy tinggi bisa menipu: model yang selalu menebak 'tidak melonjak' pun akurat sekitar 90%."
    )

with tab5:
    st.subheader("Simulasi peluang lonjakan")
    mdl = load_model()
    if mdl is None:
        st.warning("File model_simulasi.joblib tidak ditemukan di folder aplikasi.")
    else:
        st.caption(
            f"Klasifikasi memakai **{mdl['nama']}** (+ kalibrasi Platt, memakai negara, kategori, dan indikator harga). "
            "Prediksi perubahan % memakai model regresi tunggal berbasis indikator historis harga."
        )
        FITUR_UTAMA = {"mom_1", "d_lag_6", "dev_roll_6", "roll_std_3", "peer_spike_share", "peer_mom1"}
        with st.form("simulasi"):
            c1, c2, c3 = st.columns(3)
            ctry = c1.selectbox("Negara", mdl["opsi_kategori"]["countryiso3"])
            cat = c2.selectbox("Kategori", mdl["opsi_kategori"]["category"])
            bln = c3.slider("Bulan kalender saat ini", 1, 12, 6)

            vals = {}
            if any(f_ in mdl["info_fitur"] for f_ in ("month_sin", "month_cos")):
                vals["month_sin"] = float(np.sin(2 * np.pi * bln / 12))
                vals["month_cos"] = float(np.cos(2 * np.pi * bln / 12))

            utama_list = [(k, v) for k, v in mdl["info_fitur"].items() if k in FITUR_UTAMA]
            lanjutan_list = [
                (k, v)
                for k, v in mdl["info_fitur"].items()
                if k not in FITUR_UTAMA and k not in ("month_sin", "month_cos")
            ]

            st.markdown("**Indikator utama**")
            cols_u = st.columns(3)
            for idx, (feat, inf) in enumerate(utama_list):
                vals[feat] = render_sim_input(cols_u[idx % 3], feat, inf)

            if lanjutan_list:
                with st.expander("Pengaturan fitur lanjutan (opsional — nilai default = median historis)"):
                    cols_l = st.columns(3)
                    for idx, (feat, inf) in enumerate(lanjutan_list):
                        vals[feat] = render_sim_input(cols_l[idx % 3], feat, inf)

            submit = st.form_submit_button("Hitung Risiko", type="primary")

        if submit:
            row = pd.DataFrame([{**vals, "countryiso3": ctry, "category": cat}])
            raw = mdl["model"].predict_proba(row[mdl["fitur_numerik"] + mdl["fitur_kategori"]])[:, 1]
            p = float(mdl["kalibrator"].predict_proba(logit(raw))[:, 1][0])
            lab = level_of(p, mdl["level"]["batas"], mdl["level"]["label"])
            chg = float(np.exp(mdl["regresi"].predict(row[mdl["fitur_regresi"]].fillna(0))[0]) - 1) * 100

            m1, m2, m3 = st.columns(3)
            m1.metric("Peluang lonjakan bulan depan", f"{p:.1%}")
            m2.metric("Level risiko", lab)
            m3.metric("Prediksi perubahan harga", f"{chg:+.1f}%")
            if p >= mdl["ambang"]:
                st.error("Alarm: kondisi ini melewati ambang peringatan model.")
            else:
                st.success("Di bawah ambang peringatan model.")

with st.expander("ℹ️ Tentang aplikasi"):
    st.markdown(
        "Aplikasi ini menampilkan hasil proyek IS411 Data Modelling: model machine learning yang memperkirakan "
        "peluang harga pangan eceran naik lebih dari 10% pada bulan berikutnya, untuk ribuan pasangan pasar-komoditas "
        "di Asia Tenggara. Peluang dibagi menjadi tiga level risiko agar mudah dipakai sebagai daftar pantauan. "
        "Hasil model adalah alat bantu penyaringan awal, bukan pengganti verifikasi lapangan."
    )
