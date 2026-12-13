import numpy as np
import pandas as pd
import streamlit as st
from utils import baca_csv_fitur, contoh_csv_prediksi, daftar_fitur, hero, model_prediksi

hero("Prediksi Massal (CSV)", "Unggah file CSV dengan fitur sensor UCI HAR untuk prediksi banyak baris.")

daftar_m = model_prediksi()
fitur_wajib = daftar_fitur()
pilihan_model = st.selectbox("Pilih model:", list(daftar_m.keys()), key="massal_model")

st.caption(
    f"Format: CSV/TXT dengan {len(fitur_wajib)} kolom fitur sensor. "
    "File tanpa header (misalnya X_test.txt) dan pemisah koma/titik koma juga didukung."
)
st.download_button(
    "Unduh contoh CSV (60 baris)",
    data=contoh_csv_prediksi(),
    file_name="contoh_prediksi_massal.csv",
    mime="text/csv",
    key="dl_contoh_massal",
)
berkas = st.file_uploader("Unggah file CSV/TXT:", type=["csv", "txt"], key="massal_csv")

if berkas is not None:
    try:
        with st.spinner("Membaca file dan menjalankan prediksi..."):
            df_up = baca_csv_fitur(berkas.getvalue(), fitur_wajib)
            m = daftar_m[pilihan_model]
            pred = m.predict(df_up[fitur_wajib])
    except ValueError as exc:
        st.error(str(exc))
    except Exception as exc:
        st.error(f"Terjadi kesalahan saat memproses file: {exc}")
    else:
        hasil_df = df_up.copy()
        hasil_df["Prediksi_Kelas"] = pred
        hasil_df["Prediksi_Kategori"] = np.where(pred == 1, "Dinamis", "Statis")

        n_dinamis = int((pred == 1).sum())
        n_statis = len(pred) - n_dinamis
        st.success(f"Prediksi selesai untuk {len(hasil_df):,} baris.".replace(",", "."))

        sel_kosong = int(df_up[fitur_wajib].isna().sum().sum())
        if sel_kosong:
            st.warning(
                f"{sel_kosong:,} sel kosong/tidak valid akan diisi median oleh pipeline model.".replace(",", ".")
            )

        c1, c2, c3 = st.columns(3)
        c1.metric("Total baris", f"{len(hasil_df):,}".replace(",", "."))
        c2.metric("Dinamis", f"{n_dinamis:,}".replace(",", "."))
        c3.metric("Statis", f"{n_statis:,}".replace(",", "."))

        st.bar_chart(hasil_df["Prediksi_Kategori"].value_counts())

        st.subheader("Contoh Hasil")
        st.dataframe(
            hasil_df[["Prediksi_Kategori", "Prediksi_Kelas"]].head(50),
            width="stretch",
        )
        st.download_button(
            "Unduh Hasil Prediksi (CSV)",
            data=hasil_df.to_csv(index=False).encode("utf-8-sig"),
            file_name="hasil_prediksi_har.csv",
            mime="text/csv",
            key="dl_hasil_har",
        )
        st.caption("File hasil memuat seluruh kolom asli ditambah kolom Prediksi_Kelas dan Prediksi_Kategori.")
