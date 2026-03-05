import os
import sys
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from sklearn.decomposition import PCA

# ── Absolute paths (works locally + Streamlit Cloud) ─────────────────────────
BASE_DIR  = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "notebook", "data", "credit_card_data.csv")
ART_DIR   = os.path.join(BASE_DIR, "artifacts")
sys.path.insert(0, BASE_DIR)

from src.pipeline.train_pipeline import TrainPipeline
from src.utils import load_object

st.set_page_config("💳 Credit Card Clustering", layout="wide")
st.title("💳 Credit Card Customer Clustering")

PALETTE = px.colors.qualitative.Bold

with st.sidebar:
    algo = st.selectbox("Algorithm", ["KMeans", "Agglomerative", "DBSCAN"])
    k    = st.slider("Clusters (K)", 2, 10, 4) if algo != "DBSCAN" else None
    eps  = st.slider("eps",          0.5, 5.0, 1.5) if algo == "DBSCAN" else None
    mins = st.slider("min_samples",  2, 20, 5)      if algo == "DBSCAN" else None
    run  = st.button("🚀 Run Pipeline", use_container_width=True)

if "result" not in st.session_state:
    st.session_state.result = None

if run:
    with st.spinner("Running full pipeline (ingest → transform → train)…"):
        kwargs = {"eps": eps, "min_samples": mins} if algo == "DBSCAN" else {}
        labels, metrics, cols = TrainPipeline().run(algo, k or 4, **kwargs)
        df_raw = pd.read_csv(os.path.join(ART_DIR, "raw.csv")).drop(columns=["CUST_ID"], errors="ignore")
        st.session_state.result = dict(labels=labels, metrics=metrics, cols=cols, df=df_raw)
    st.success("✅ Pipeline complete!")

t1, t2, t3, t4 = st.tabs(["📋 Data & EDA", "📐 Elbow", "🎯 Results", "📊 Profiles"])

# ── Tab 1 ─────────────────────────────────────────────────────────────────────
with t1:
    df_raw = pd.read_csv(DATA_PATH)
    c1,c2,c3 = st.columns(3)
    c1.metric("Customers", f"{len(df_raw):,}")
    c2.metric("Features",  len(df_raw.columns) - 1)
    c3.metric("Missing",   int(df_raw.isnull().sum().sum()))
    st.dataframe(df_raw.head(200), use_container_width=True)

    feat = st.selectbox("Explore feature", df_raw.select_dtypes("number").columns.tolist())
    a, b = st.columns(2)
    a.plotly_chart(px.histogram(df_raw, x=feat, nbins=50, template="plotly_white",
                   color_discrete_sequence=["#7c3aed"]), use_container_width=True)
    num = df_raw.select_dtypes("number")
    b.plotly_chart(px.imshow(num.corr().round(2), color_continuous_scale="RdBu_r",
                   text_auto=".1f", template="plotly_white", height=420), use_container_width=True)

# ── Tab 2 ─────────────────────────────────────────────────────────────────────
with t2:
    @st.cache_data
    def elbow_data():
        from sklearn.cluster import KMeans
        from sklearn.metrics import silhouette_score
        from sklearn.impute import SimpleImputer
        from sklearn.preprocessing import StandardScaler
        df = pd.read_csv(DATA_PATH).drop(columns=["CUST_ID"], errors="ignore")
        X = StandardScaler().fit_transform(SimpleImputer(strategy="median").fit_transform(df))
        ks, inertia, sil = range(2,11), [], []
        for k in ks:
            km = KMeans(n_clusters=k, random_state=42, n_init=10).fit(X)
            inertia.append(km.inertia_)
            sil.append(silhouette_score(X, km.labels_, sample_size=2000, random_state=42))
        return list(ks), inertia, sil

    ks, inertia, sil = elbow_data()
    edf = pd.DataFrame({"K": ks, "Inertia": inertia, "Silhouette": sil})
    a, b = st.columns(2)
    a.plotly_chart(px.line(edf, x="K", y="Inertia",    markers=True, template="plotly_white",
                   title="Elbow Curve",     color_discrete_sequence=["#7c3aed"]), use_container_width=True)
    b.plotly_chart(px.line(edf, x="K", y="Silhouette", markers=True, template="plotly_white",
                   title="Silhouette",      color_discrete_sequence=["#f59e0b"]), use_container_width=True)
    st.dataframe(edf.style.highlight_max(subset=["Silhouette"], color="#d8b4fe")
                           .highlight_min(subset=["Inertia"],   color="#d8b4fe"),
                 use_container_width=True, hide_index=True)

# ── Tab 3 ─────────────────────────────────────────────────────────────────────
with t3:
    if not st.session_state.result:
        st.info("👈 Click **Run Pipeline** in the sidebar.")
    else:
        r = st.session_state.result
        labels, metrics = r["labels"], r["metrics"]
        m1,m2,m3,m4 = st.columns(4)
        m1.metric("Clusters",           len(set(l for l in labels if l != -1)))
        m2.metric("Silhouette",         metrics.get("silhouette","—"))
        m3.metric("Davies-Bouldin",     metrics.get("davies_bouldin","—"))
        m4.metric("Calinski-Harabasz",  f"{metrics.get('calinski_harabasz',0):,.0f}")

        pre = load_object(os.path.join(ART_DIR, "preprocessor.pkl"))
        df  = r["df"]
        X   = pre.transform(df)
        pca = PCA(2, random_state=42).fit_transform(X)
        pdf = pd.DataFrame(pca, columns=["PC1","PC2"])
        pdf["Cluster"] = labels.astype(str)
        st.plotly_chart(px.scatter(pdf, x="PC1", y="PC2", color="Cluster",
                        opacity=0.6, template="plotly_white", title="PCA 2D View",
                        color_discrete_sequence=PALETTE), use_container_width=True)

        sizes = pd.Series(labels).value_counts().reset_index()
        sizes.columns = ["Cluster","Count"]; sizes["Cluster"] = sizes["Cluster"].astype(str)
        st.plotly_chart(px.bar(sizes, x="Cluster", y="Count", color="Cluster",
                        template="plotly_white", title="Cluster Sizes",
                        color_discrete_sequence=PALETTE), use_container_width=True)

# ── Tab 4 ─────────────────────────────────────────────────────────────────────
with t4:
    if not st.session_state.result:
        st.info("👈 Click **Run Pipeline** in the sidebar.")
    else:
        r  = st.session_state.result
        df = r["df"].copy()
        df["Cluster"] = r["labels"].astype(str)
        cols = r["cols"]

        st.dataframe(df.groupby("Cluster")[cols].mean().round(2).T
                       .style.background_gradient(cmap="Purples", axis=1),
                     use_container_width=True)

        feat2 = st.selectbox("Feature for box plot", cols)
        st.plotly_chart(px.box(df, x="Cluster", y=feat2, color="Cluster",
                        template="plotly_white", color_discrete_sequence=PALETTE),
                        use_container_width=True)

        st.download_button("⬇️ Download Clustered CSV",
                           df.to_csv(index=False), "clustered.csv", "text/csv")