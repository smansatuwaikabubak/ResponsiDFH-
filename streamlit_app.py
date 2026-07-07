"""
Aplikasi Streamlit: Pelatihan Model Random Forest
==================================================
Fitur:
- Upload file CSV
- Pilih kolom target secara interaktif
- Deteksi otomatis: klasifikasi atau regresi
- Preprocessing otomatis (missing value, encoding kategorikal, scaling)
- Training Random Forest + evaluasi
- Visualisasi feature importance
- Download model hasil training (.pkl)
"""

import streamlit as st
import pandas as pd
import numpy as np
import pickle
import io

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report,
    mean_squared_error, mean_absolute_error, r2_score
)

import matplotlib.pyplot as plt
import seaborn as sns

st.set_page_config(page_title="Random Forest Trainer", layout="wide")
st.title("🌲 Pelatihan Model Random Forest")
st.caption("Upload data, pilih target, dan latih model secara interaktif.")

# ---------------------------------------------------------
# 1. UPLOAD DATA
# ---------------------------------------------------------
st.header("1. Upload Dataset")
uploaded_file = st.file_uploader("Upload file CSV", type=["csv"])

if uploaded_file is None:
    st.info("Silakan upload file CSV untuk memulai.")
    st.stop()

df = pd.read_csv(uploaded_file)
st.write(f"Dataset berhasil dimuat: **{df.shape[0]} baris, {df.shape[1]} kolom**")
with st.expander("Lihat contoh data"):
    st.dataframe(df.head(20))

with st.expander("Lihat ringkasan missing value"):
    missing = df.isna().mean().sort_values(ascending=False) * 100
    st.dataframe(missing[missing > 0].rename("Persentase Missing (%)").round(2))

# ---------------------------------------------------------
# 2. PILIH TARGET DAN FITUR
# ---------------------------------------------------------
st.header("2. Pilih Target dan Fitur")

target_col = st.selectbox("Pilih kolom target (yang ingin diprediksi)", options=df.columns)

feature_candidates = [c for c in df.columns if c != target_col]
selected_features = st.multiselect(
    "Pilih kolom fitur (default: semua kolom lain)",
    options=feature_candidates,
    default=feature_candidates
)

if len(selected_features) == 0:
    st.warning("Pilih minimal satu fitur.")
    st.stop()

# Buang baris yang targetnya kosong
data = df[selected_features + [target_col]].dropna(subset=[target_col]).copy()
st.write(f"Data setelah membuang baris dengan target kosong: **{data.shape[0]} baris**")

X = data[selected_features]
y = data[target_col]

# Deteksi tipe masalah: klasifikasi atau regresi
is_classification = (y.dtype == "object") or (y.nunique() <= 15)

st.write(f"Tipe target terdeteksi otomatis: **{'Klasifikasi' if is_classification else 'Regresi'}**")
problem_type = st.radio(
    "Konfirmasi tipe masalah",
    options=["Klasifikasi", "Regresi"],
    index=0 if is_classification else 1,
    horizontal=True
)
is_classification = (problem_type == "Klasifikasi")

# ---------------------------------------------------------
# 3. PENGATURAN MODEL
# ---------------------------------------------------------
st.header("3. Pengaturan Model")

col1, col2, col3 = st.columns(3)
with col1:
    n_estimators = st.slider("n_estimators (jumlah pohon)", 10, 500, 100, step=10)
with col2:
    max_depth = st.slider("max_depth (0 = tanpa batas)", 0, 50, 0, step=1)
with col3:
    test_size = st.slider("Proporsi data testing", 0.1, 0.5, 0.2, step=0.05)

random_state = st.number_input("random_state", value=42, step=1)
max_depth = None if max_depth == 0 else max_depth

# ---------------------------------------------------------
# 4. TRAINING
# ---------------------------------------------------------
st.header("4. Latih Model")

if st.button("🚀 Mulai Training", type="primary"):

    numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = X.select_dtypes(exclude=[np.number]).columns.tolist()

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median"))
    ])
    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer([
        ("num", numeric_pipeline, numeric_cols),
        ("cat", categorical_pipeline, categorical_cols)
    ])

    if is_classification:
        model = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            random_state=random_state
        )
    else:
        model = RandomForestRegressor(
            n_estimators=n_estimators,
            max_depth=max_depth,
            random_state=random_state
        )

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("model", model)
    ])

    stratify = y if is_classification and y.nunique() > 1 else None
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=stratify
    )

    with st.spinner("Melatih model..."):
        pipeline.fit(X_train, y_train)
        y_pred = pipeline.predict(X_test)

    st.success("Training selesai!")

    # -------------------------------------------------
    # 5. EVALUASI
    # -------------------------------------------------
    st.header("5. Hasil Evaluasi")

    if is_classification:
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, average="weighted", zero_division=0)
        rec = recall_score(y_test, y_pred, average="weighted", zero_division=0)
        f1 = f1_score(y_test, y_pred, average="weighted", zero_division=0)

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Accuracy", f"{acc:.3f}")
        m2.metric("Precision", f"{prec:.3f}")
        m3.metric("Recall", f"{rec:.3f}")
        m4.metric("F1-Score", f"{f1:.3f}")

        st.subheader("Confusion Matrix")
        cm = confusion_matrix(y_test, y_pred, labels=sorted(y.unique()))
        fig, ax = plt.subplots(figsize=(6, 5))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                    xticklabels=sorted(y.unique()), yticklabels=sorted(y.unique()), ax=ax)
        ax.set_xlabel("Prediksi")
        ax.set_ylabel("Aktual")
        st.pyplot(fig)

        st.subheader("Classification Report")
        report = classification_report(y_test, y_pred, output_dict=True, zero_division=0)
        st.dataframe(pd.DataFrame(report).transpose().round(3))

    else:
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        mae = mean_absolute_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)

        m1, m2, m3 = st.columns(3)
        m1.metric("RMSE", f"{rmse:.3f}")
        m2.metric("MAE", f"{mae:.3f}")
        m3.metric("R² Score", f"{r2:.3f}")

        st.subheader("Prediksi vs Aktual")
        fig, ax = plt.subplots(figsize=(6, 5))
        ax.scatter(y_test, y_pred, alpha=0.4)
        lims = [min(y_test.min(), y_pred.min()), max(y_test.max(), y_pred.max())]
        ax.plot(lims, lims, "r--")
        ax.set_xlabel("Aktual")
        ax.set_ylabel("Prediksi")
        st.pyplot(fig)

    # -------------------------------------------------
    # 6. FEATURE IMPORTANCE
    # -------------------------------------------------
    st.header("6. Feature Importance")

    ohe_feature_names = []
    if categorical_cols:
        ohe = pipeline.named_steps["preprocessor"].named_transformers_["cat"].named_steps["onehot"]
        ohe_feature_names = list(ohe.get_feature_names_out(categorical_cols))
    all_feature_names = numeric_cols + ohe_feature_names

    importances = pipeline.named_steps["model"].feature_importances_
    imp_df = pd.DataFrame({
        "feature": all_feature_names,
        "importance": importances
    }).sort_values("importance", ascending=False).head(20)

    fig, ax = plt.subplots(figsize=(8, max(4, len(imp_df) * 0.3)))
    sns.barplot(data=imp_df, x="importance", y="feature", ax=ax, color="seagreen")
    ax.set_title("Top 20 Feature Importance")
    st.pyplot(fig)

    # -------------------------------------------------
    # 7. DOWNLOAD MODEL
    # -------------------------------------------------
    st.header("7. Download Model")
    buffer = io.BytesIO()
    pickle.dump(pipeline, buffer)
    buffer.seek(0)

    st.download_button(
        label="💾 Download Model (.pkl)",
        data=buffer,
        file_name="random_forest_model.pkl",
        mime="application/octet-stream"
    )

    st.session_state["trained_pipeline"] = pipeline