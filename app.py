
import streamlit as st
import pandas as pd
import numpy as np
from io import BytesIO
import matplotlib.pyplot as plt
import plotly.express as px
from sklearn.impute import SimpleImputer, KNNImputer
from sklearn.preprocessing import StandardScaler, MinMaxScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.manifold import TSNE
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, accuracy_score
from sklearn.neighbors import KNeighborsClassifier
import base64
import tempfile

# UMAP import wrapped to fail gracefully if not installed
try:
    import umap
except Exception:
    try:
        import umap.umap_ as umap
    except Exception:
        umap = None

st.set_page_config(layout="wide", page_title="Dimensionality Reduction Explorer")

st.title("Dimensionality Reduction Explorer — Streamlit App")
st.markdown("App creada para el examen — incluye preprocesamiento, PCA, LDA, t-SNE, UMAP, y métricas interactivas.")

# Sidebar - data upload / settings
st.sidebar.header("1) Datos")
uploaded = st.sidebar.file_uploader("Sube un CSV", type=["csv"])

if uploaded is not None:
    df = pd.read_csv(uploaded)
else:
    st.warning("Por favor, sube un archivo CSV para continuar.")
    st.stop()

st.sidebar.write(f"Dimensiones: {df.shape[0]} filas x {df.shape[1]} columnas")

# Show sample
if st.sidebar.checkbox("Mostrar primeras filas"):
    st.dataframe(df.head())

# Auto detect numerical features and target
all_columns = df.columns.tolist()
numeric_cols = df.select_dtypes(include=["int64","float64"]).columns.tolist()
categorical_cols = df.select_dtypes(include=["object","category","bool"]).columns.tolist()

st.sidebar.markdown("**Columnas detectadas**")
st.sidebar.write(f"Numeric: {len(numeric_cols)} — {numeric_cols[:10]}")
st.sidebar.write(f"Categorical: {len(categorical_cols)} — {categorical_cols[:10]}")

# Target selection
st.sidebar.header("2) Target / etiqueta")
target = st.sidebar.selectbox("Selecciona la columna target (si aplica)", options=[None]+all_columns, index=0)
if target is None or target == "None":
    has_target = False
else:
    has_target = True

# Preprocessing options
st.sidebar.header("3) Preprocesamiento")
impute_strategy = st.sidebar.selectbox("Estrategia de imputación (NaNs)", options=["none","median","most_frequent","knn"], index=1)
scale_method = st.sidebar.selectbox("Escalado", options=["none","standard","minmax"], index=1)
test_size = st.sidebar.slider("Tamaño test (frac)", min_value=0.1, max_value=0.5, value=0.25, step=0.05)

encode_cats = st.sidebar.checkbox("Codificar categóricas (LabelEncoding for simplicity)", value=True)

# Column selection to use for embeddings
st.sidebar.header("4) Selección de features")
default_features = numeric_cols.copy()
selected_features = st.sidebar.multiselect("Elige features numéricas para reducción (mín 2)", options=numeric_cols, default=default_features[:8])

# Imputation & cleaning
st.header("Preprocesamiento")
st.write("Resumen de NA por columna:")
na_summary = df.isna().mean().round(4)*100
st.dataframe(na_summary[na_summary>0])

df_proc = df.copy()

# Encode categorical if requested
label_encoders = {}
if encode_cats and len(categorical_cols)>0:
    st.write("Codificando columnas categóricas con LabelEncoder:", categorical_cols)
    for col in categorical_cols:
        le = LabelEncoder()
        df_proc[col] = df_proc[col].astype(str)
        try:
            df_proc[col] = le.fit_transform(df_proc[col])
            label_encoders[col] = le
        except Exception:
            pass

# Imputation
if impute_strategy != "none":
    st.write("Imputación:", impute_strategy)
    if impute_strategy == "knn":
        imputer = KNNImputer(n_neighbors=5)
    else:
        imputer = SimpleImputer(strategy=impute_strategy)
    # Apply only to numeric columns used
    cols_for_impute = selected_features.copy()
    df_proc[cols_for_impute] = imputer.fit_transform(df_proc[cols_for_impute])

# Scaling
if scale_method == "standard":
    scaler = StandardScaler()
    df_proc[selected_features] = scaler.fit_transform(df_proc[selected_features])
elif scale_method == "minmax":
    scaler = MinMaxScaler()
    df_proc[selected_features] = scaler.fit_transform(df_proc[selected_features])

st.write("Datos preprocesados — muestra")
st.dataframe(df_proc[selected_features].head())

# Train/test split if target exists
if has_target:
    X = df_proc[selected_features]
    y = df_proc[target]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=42, stratify=y)
else:
    X = df_proc[selected_features]
    y = None
    X_train = X_test = None

st.sidebar.header("5) Método y parámetros")

method = st.sidebar.selectbox("Selecciona método", options=["PCA","LDA","t-SNE","UMAP"])
# Common: compute 2D embeddings
n_components = 2

# Parameters for each method
# PCA
pca_n = st.sidebar.slider("PCA: n_components", min_value=2, max_value=min(10, len(selected_features)), value=2)

# t-SNE params
perplexity = st.sidebar.slider("t-SNE: perplexity", 5, 50, 30)
tsne_lr = st.sidebar.selectbox("t-SNE: learning_rate", options=["auto",200,500,1000], index=0)

# UMAP params
umap_n_neighbors = st.sidebar.slider("UMAP: n_neighbors", 2, 50, 15)
umap_min_dist = st.sidebar.slider("UMAP: min_dist", 0.0, 0.99, 0.1, step=0.01)

# Execute method
st.header("Reducción de dimensionalidad y visualización")

@st.cache_data(show_spinner=False)
def compute_pca(X, n_components=2):
    pca = PCA(n_components=n_components, random_state=42)
    Xp = pca.fit_transform(X)
    return pca, Xp

@st.cache_data(show_spinner=False)
def compute_lda(X, y, n_components=2):
    lda = LDA(n_components=n_components)
    Xl = lda.fit_transform(X, y)
    return lda, Xl

@st.cache_data(show_spinner=False)
def compute_tsne(X, n_components=2, perplexity=30, learning_rate="auto"):
    if learning_rate == "auto":
        ts = TSNE(n_components=n_components, perplexity=perplexity, learning_rate="auto", random_state=42, init="random")
    else:
        ts = TSNE(n_components=n_components, perplexity=perplexity, learning_rate=float(learning_rate), random_state=42, init="random")
    Xt = ts.fit_transform(X)
    return Xt

@st.cache_data(show_spinner=False)
def compute_umap(X, n_components=2, n_neighbors=15, min_dist=0.1):
    if umap is None:
        raise RuntimeError("UMAP no está instalado en el entorno. Instálalo con 'pip install umap-learn'.")
    reducer = umap.UMAP(n_components=n_components, n_neighbors=n_neighbors, min_dist=min_dist, random_state=42)
    Xu = reducer.fit_transform(X)
    return Xu

embedding = None
model_obj = None
method_info = {}

try:
    if method == "PCA":
        model_obj, embedding = compute_pca(df_proc[selected_features], n_components=pca_n)
        method_info["explained_variance_ratio"] = getattr(model_obj, "explained_variance_ratio_", None)
    elif method == "LDA":
        if not has_target:
            st.error("LDA requiere una columna target. Selecciona una en el sidebar.")
        else:
            max_components = min(len(selected_features), df_proc[target].nunique() - 1)
            if n_components > max_components:
                st.warning(f"Reduciendo n_components de {n_components} a {max_components} (limitación matemática de LDA).")
                n_comp_use = max_components
            else:
                n_comp_use = n_components

            model_obj, embedding = compute_lda(df_proc[selected_features], df_proc[target], n_components=n_comp_use)
    elif method == "t-SNE":
        embedding = compute_tsne(df_proc[selected_features], n_components=n_components, perplexity=perplexity, learning_rate=tsne_lr)
    elif method == "UMAP":
        if umap is None:
            st.warning("UMAP no instalado — instala umap-learn. Intentando seguir sin UMAP.")
        else:
            embedding = compute_umap(df_proc[selected_features], n_components=n_components, n_neighbors=umap_n_neighbors, min_dist=umap_min_dist)
except Exception as e:
    st.exception(e)

if embedding is None:
    st.stop()

n_dims = embedding.shape[1]
cols = [f"Dim{i+1}" for i in range(n_dims)]
emb_df = pd.DataFrame(embedding, columns=cols, index=df_proc.index)
emb_df.index = df_proc.index
if has_target:
    emb_df["target"] = df_proc[target].values

# Show embedding
st.subheader(f"Embedding 2D — {method}")
fig = px.scatter(
    emb_df,
    x="Dim1",
    y="Dim2" if "Dim2" in emb_df.columns else "Dim1",
    color="target" if has_target else None,
    hover_data=[emb_df.index.astype(str)]
)

# PCA scree plot
if method=="PCA":
    evr = method_info.get("explained_variance_ratio", None)
    if evr is not None:
        st.subheader("Scree plot (varianza explicada)")
        fig2 = px.bar(x=[f"PC{i+1}" for i in range(len(evr))], y=evr, labels={"x":"Componente","y":"Varianza explicada"})
        st.plotly_chart(fig2, use_container_width=True)

# Evaluation metrics
st.header("Evaluación y comparación")
metrics = {}
# Supervised accuracy using kNN on embedding (if has_target)
if has_target:
    try:
        knn = KNeighborsClassifier(n_neighbors=5)
        # train/test split done earlier
        # train knn on embedding of training set
        X_emb = emb_df.loc[X.index, emb_df.columns[:-1] if has_target else emb_df.columns]  # todas las dims salvo 'target'
        X_emb_test = emb_df.loc[X_test.index, emb_df.columns[:-1] if has_target else emb_df.columns]
        knn.fit(X_emb, y.loc[X.index])
        y_pred = knn.predict(X_emb_test)
        acc = accuracy_score(y_test, y_pred)
        metrics["knn_accuracy_2d"] = acc
        st.write(f"Accuracy kNN (k=5) sobre embedding 2D: **{acc:.4f}**")
    except Exception as e:
        st.write("Error calculando accuracy:", e)

# Unsupervised silhouette using kmeans
try:
    k_for_kmeans = st.sidebar.slider("k-means: n_clusters (para silhouette)", 2, 10, 3)
    km = KMeans(n_clusters=k_for_kmeans, random_state=42)
    feature_cols = emb_df.columns[:-1] if has_target else emb_df.columns
    labels_km = km.fit_predict(emb_df[feature_cols])
    sil = silhouette_score(emb_df[feature_cols], labels_km)
    metrics["silhouette"] = sil
    st.write(f"Silhouette (kmeans, k={k_for_kmeans}) sobre embedding 2D: **{sil:.4f}**")
except Exception as e:
    st.write("Error calculando silhouette:", e)

# Quick summary table for methods (example row for current method)
st.subheader("Resumen (comparación rápida)")
summary = pd.DataFrame([{
    "method": method,
    "knn_accuracy_2d": metrics.get("knn_accuracy_2d", np.nan),
    "silhouette": metrics.get("silhouette", np.nan)
}])
st.table(summary)

# Export buttons
st.header("Exportar resultados")
def convert_df_to_csv(df):
    return df.to_csv(index=True).encode('utf-8')

csv = convert_df_to_csv(emb_df)
st.download_button("Descargar embedding (CSV)", data=csv, file_name=f"embedding_{method}.csv", mime="text/csv")

# Download figure as png
img_bytes = fig.to_image(format="png", scale=2)
st.download_button("Descargar figura (PNG)", data=img_bytes, file_name=f"embedding_{method}.png", mime="image/png")

st.markdown("---")
st.write("Notas:")
st.write("- Usa 'Label encoding' simple para categóricas; si necesitas one-hot adapta el código.")
st.write("- Para UMAP asegúrate de instalar `umap-learn` en el entorno.")
