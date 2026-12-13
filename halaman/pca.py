import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from utils import hero, pca_penuh, siapkan_xy, tata_letak_plotly

hero("Reduksi Dimensi (PCA)", "Proyeksi komponen utama fitur sensor UCI HAR.")

X, y = siapkan_xy()
Z, cum_evr = pca_penuh()

n_max = int(X.shape[1])
n_98 = max(2, int(np.searchsorted(cum_evr, 0.98)) + 1)
n_95 = int(np.searchsorted(cum_evr, 0.95)) + 1
n_99 = int(np.searchsorted(cum_evr, 0.99)) + 1

n_comp = st.slider(
    "Jumlah komponen PCA:",
    2,
    n_max,
    n_98,
    key="pca_n_komponen",
)

cum_now = float(cum_evr[n_comp - 1])
st.metric("Kumulatif Variansi Dijelaskan", f"{cum_now * 100:.2f}%")
st.caption(
    f"Target 98% tercapai pada {n_98} komponen. "
    f"95% = {n_95} komponen, 99% = {n_99} komponen (dari {n_max} fitur)."
)
if cum_now < 0.98:
    st.warning(
        f"Variansi kumulatif masih {cum_now * 100:.2f}%. "
        f"Naikkan slider ke minimal {n_98} komponen agar mencapai 98%."
    )

with st.expander("Lihat kurva variansi kumulatif"):
    df_var = pd.DataFrame({
        "Jumlah komponen": np.arange(1, n_max + 1),
        "Variansi kumulatif (%)": cum_evr * 100,
    })
    fig_var = px.line(
        df_var,
        x="Jumlah komponen",
        y="Variansi kumulatif (%)",
        title="Kurva Variansi Kumulatif PCA",
    )
    fig_var.add_hline(
        y=98,
        line_dash="dash",
        line_color="#e63946",
        annotation_text="Target 98%",
        annotation_position="bottom right",
    )
    fig_var.add_vline(
        x=n_comp,
        line_dash="dot",
        line_color="#2563eb",
        annotation_text=f"{n_comp} komponen",
        annotation_position="top right",
    )
    st.plotly_chart(tata_letak_plotly(fig_var), width="stretch")

df_pca = pd.DataFrame({
    "PC1": Z[:, 0],
    "PC2": Z[:, 1],
    "Kelas": np.where(y.values == 1, "Dinamis", "Statis"),
})
fig = px.scatter(
    df_pca.sample(n=min(2000, len(df_pca)), random_state=42),
    x="PC1",
    y="PC2",
    color="Kelas",
    title="Proyeksi PCA (PC1 vs PC2)",
)
st.plotly_chart(tata_letak_plotly(fig), width="stretch")
st.caption(
    f"PC1 menjelaskan {cum_evr[0] * 100:.2f}% dan PC2 "
    f"{(cum_evr[1] - cum_evr[0]) * 100:.2f}% variansi."
)
