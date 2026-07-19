import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.cluster import KMeans
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    mean_absolute_error, r2_score,
    classification_report, confusion_matrix,
    accuracy_score
)
import warnings
warnings.filterwarnings("ignore")

# ─── Page Config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Healthcare Analytics Dashboard",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─── Custom CSS ───────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main-title {
        font-size: 2.2rem; font-weight: 700;
        color: #1a3c5e; text-align: center; margin-bottom: 0.2rem;
    }
    .subtitle {
        font-size: 1rem; color: #5a7a9a;
        text-align: center; margin-bottom: 2rem;
    }
    .algo-card {
        background: linear-gradient(135deg, #f0f7ff, #e8f4fd);
        border-left: 5px solid #2196F3;
        border-radius: 8px; padding: 1rem 1.2rem; margin-bottom: 1rem;
    }
    .algo-card h4 { color: #1a3c5e; margin: 0 0 0.4rem 0; }
    .algo-card p  { color: #4a6a8a; margin: 0; font-size: 0.9rem; }
    .metric-card {
        background: #ffffff; border-radius: 10px;
        padding: 1rem; box-shadow: 0 2px 8px rgba(0,0,0,0.08);
        text-align: center;
    }
    .metric-card .val {
        font-size: 1.8rem; font-weight: 700; color: #1a3c5e;
    }
    .metric-card .lbl { color: #6b8a9e; font-size: 0.85rem; }
    .section-header {
        font-size: 1.3rem; font-weight: 700;
        color: #1a3c5e; border-bottom: 2px solid #2196F3;
        padding-bottom: 0.4rem; margin: 1.5rem 0 1rem 0;
    }
    .insight-box {
        background: #fff8e1; border-left: 4px solid #ffc107;
        border-radius: 6px; padding: 0.8rem 1rem; margin-top: 0.8rem;
        font-size: 0.9rem; color: #5a4a00;
    }
</style>
""", unsafe_allow_html=True)

# ─── Load & Preprocess Data ───────────────────────────────────────────────────
@st.cache_data
def load_data():
    df = pd.read_csv("healthcare_dataset.csv")
    df.columns = df.columns.str.strip()
    df["Date of Admission"] = pd.to_datetime(df["Date of Admission"], errors="coerce")
    df["Discharge Date"]    = pd.to_datetime(df["Discharge Date"],    errors="coerce")
    df["Length of Stay"]    = (df["Discharge Date"] - df["Date of Admission"]).dt.days
    df["Year"]              = df["Date of Admission"].dt.year
    df["Month"]             = df["Date of Admission"].dt.month
    df = df[df["Billing Amount"] > 0]      # drop negative billing
    df = df.dropna(subset=["Length of Stay"])
    return df

df = load_data()

# ─── Sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.image("https://img.icons8.com/fluency/96/hospital.png", width=70)
    st.markdown("## 🏥 Healthcare Analytics")
    st.markdown("---")
    page = st.radio(
        "Navigasi",
        ["📊 Overview Data",
         "📈 Regresi — Prediksi Biaya",
         "🎯 Klasifikasi — Prediksi Hasil Tes",
         "🔵 Clustering — Segmentasi Pasien"],
        label_visibility="collapsed"
    )
    st.markdown("---")
    st.markdown("**Filter Global**")
    kondisi_filter = st.multiselect(
        "Kondisi Medis",
        df["Medical Condition"].unique(),
        default=list(df["Medical Condition"].unique())
    )
    df_f = df[df["Medical Condition"].isin(kondisi_filter)]

# ══════════════════════════════════════════════════════════════════════════════
# PAGE 1 — OVERVIEW
# ══════════════════════════════════════════════════════════════════════════════
if page == "📊 Overview Data":
    st.markdown('<div class="main-title">🏥 Healthcare Analytics Dashboard</div>', unsafe_allow_html=True)
    st.markdown('<div class="subtitle">Analisis Data Rumah Sakit — 55.500 Rekam Medis Pasien</div>', unsafe_allow_html=True)

    # KPI row
    c1, c2, c3, c4, c5 = st.columns(5)
    for col, val, lbl in zip(
        [c1, c2, c3, c4, c5],
        [
            f"{len(df_f):,}",
            f"USD {df_f['Billing Amount'].mean():,.0f}",
            f"{df_f['Length of Stay'].mean():.1f} hari",
            f"{df_f['Medical Condition'].nunique()}",
            f"{df_f['Doctor'].nunique():,}"
        ],
        ["Total Pasien", "Rata-rata Biaya", "Rata-rata Rawat Inap", "Jenis Kondisi", "Total Dokter"]
    ):
        col.markdown(f"""
        <div class="metric-card">
            <div class="val">{val}</div>
            <div class="lbl">{lbl}</div>
        </div>""", unsafe_allow_html=True)

    st.markdown("")
    col1, col2 = st.columns(2)

    with col1:
        st.markdown('<div class="section-header">Distribusi Kondisi Medis</div>', unsafe_allow_html=True)
        cond_cnt = df_f["Medical Condition"].value_counts().reset_index()
        cond_cnt.columns = ["Kondisi", "Jumlah"]
        fig = px.bar(cond_cnt, x="Jumlah", y="Kondisi", orientation="h",
                     color="Jumlah", color_continuous_scale="Blues",
                     template="plotly_white")
        fig.update_layout(coloraxis_showscale=False, margin=dict(l=0,r=0,t=10,b=0))
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.markdown('<div class="section-header">Rata-rata Biaya per Kondisi</div>', unsafe_allow_html=True)
        avg_bill = df_f.groupby("Medical Condition")["Billing Amount"].mean().sort_values(ascending=True).reset_index()
        avg_bill.columns = ["Kondisi", "Rata-rata Biaya"]
        fig2 = px.bar(avg_bill, x="Rata-rata Biaya", y="Kondisi", orientation="h",
                      color="Rata-rata Biaya", color_continuous_scale="Teal",
                      template="plotly_white", text_auto=".2s")
        fig2.update_layout(coloraxis_showscale=False, margin=dict(l=0,r=0,t=10,b=0))
        st.plotly_chart(fig2, use_container_width=True)

    col3, col4 = st.columns(2)
    with col3:
        st.markdown('<div class="section-header">Distribusi Tipe Admisi</div>', unsafe_allow_html=True)
        adm = df_f["Admission Type"].value_counts().reset_index()
        adm.columns = ["Tipe", "Jumlah"]
        fig3 = px.pie(adm, names="Tipe", values="Jumlah",
                      color_discrete_sequence=["#2196F3","#21CBF3","#0D47A1"],
                      template="plotly_white", hole=0.4)
        fig3.update_layout(margin=dict(l=0,r=0,t=10,b=0))
        st.plotly_chart(fig3, use_container_width=True)

    with col4:
        st.markdown('<div class="section-header">Distribusi Hasil Tes</div>', unsafe_allow_html=True)
        tr = df_f["Test Results"].value_counts().reset_index()
        tr.columns = ["Hasil", "Jumlah"]
        fig4 = px.pie(tr, names="Hasil", values="Jumlah",
                      color_discrete_sequence=["#4CAF50","#FF9800","#F44336"],
                      template="plotly_white", hole=0.4)
        fig4.update_layout(margin=dict(l=0,r=0,t=10,b=0))
        st.plotly_chart(fig4, use_container_width=True)

    st.markdown('<div class="section-header">Tren Biaya per Tahun</div>', unsafe_allow_html=True)
    trend = df_f.groupby("Year")["Billing Amount"].mean().reset_index()
    fig5 = px.line(trend, x="Year", y="Billing Amount", markers=True,
                   template="plotly_white",
                   labels={"Billing Amount": "Rata-rata Biaya (USD)", "Year": "Tahun"})
    fig5.update_traces(line_color="#2196F3", line_width=3, marker_size=8)
    fig5.update_layout(margin=dict(l=0,r=0,t=10,b=0))
    st.plotly_chart(fig5, use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 2 — REGRESI
# ══════════════════════════════════════════════════════════════════════════════
elif page == "📈 Regresi — Prediksi Biaya":
    st.markdown('<div class="main-title">📈 Rancangan 1: Regresi Linear</div>', unsafe_allow_html=True)
    st.markdown('<div class="subtitle">Prediksi Billing Amount berdasarkan karakteristik pasien</div>', unsafe_allow_html=True)

    st.markdown("""
    <div class="algo-card">
        <h4>🔧 Algoritma: Multiple Linear Regression</h4>
        <p><b>Kolom Input (Fitur):</b> Age, Length of Stay, Gender, Medical Condition, Admission Type, Insurance Provider<br>
        <b>Kolom Target:</b> Billing Amount<br>
        <b>Cara Kerja:</b> Model mencari kombinasi bobot (koefisien) linear dari fitur-fitur input yang
        paling optimal untuk memprediksi nilai billing. Variabel kategori di-encode menjadi angka terlebih dahulu.<br>
        <b>Fungsi Pengambilan Keputusan:</b> Manajemen RS dapat memperkirakan biaya pasien di awal masuk
        sehingga bisa merencanakan anggaran, negosiasi dengan asuransi, dan memberi estimasi biaya ke pasien.</p>
    </div>
    """, unsafe_allow_html=True)

    # ── Train model
    @st.cache_data
    def train_regression(data):
        d = data.copy()
        le = LabelEncoder()
        for col in ["Gender", "Medical Condition", "Admission Type", "Insurance Provider"]:
            d[col + "_enc"] = le.fit_transform(d[col].astype(str))
        features = ["Age", "Length of Stay", "Gender_enc",
                    "Medical Condition_enc", "Admission Type_enc", "Insurance Provider_enc"]
        X = d[features].dropna()
        y = d.loc[X.index, "Billing Amount"]
        X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)
        model = LinearRegression()
        model.fit(X_tr, y_tr)
        y_pred = model.predict(X_te)
        return model, X_te, y_te, y_pred, features, le

    model_reg, X_te, y_te, y_pred, features, le = train_regression(df_f)

    # Metrics
    mae = mean_absolute_error(y_te, y_pred)
    r2  = r2_score(y_te, y_pred)

    c1, c2, c3 = st.columns(3)
    c1.markdown(f'<div class="metric-card"><div class="val">${mae:,.0f}</div><div class="lbl">Mean Absolute Error</div></div>', unsafe_allow_html=True)
    c2.markdown(f'<div class="metric-card"><div class="val">{r2:.3f}</div><div class="lbl">R² Score</div></div>', unsafe_allow_html=True)
    c3.markdown(f'<div class="metric-card"><div class="val">{len(X_te):,}</div><div class="lbl">Data Uji</div></div>', unsafe_allow_html=True)

    st.markdown("")

    col1, col2 = st.columns(2)
    with col1:
        st.markdown('<div class="section-header">Aktual vs Prediksi</div>', unsafe_allow_html=True)
        sample = pd.DataFrame({"Aktual": y_te.values[:300], "Prediksi": y_pred[:300]})
        fig = px.scatter(sample, x="Aktual", y="Prediksi",
                         opacity=0.5, template="plotly_white",
                         color_discrete_sequence=["#2196F3"])
        max_val = max(sample.max())
        fig.add_shape(type="line", x0=0, y0=0, x1=max_val, y1=max_val,
                      line=dict(color="red", dash="dash"))
        fig.update_layout(margin=dict(l=0,r=0,t=10,b=0))
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.markdown('<div class="section-header">Koefisien Fitur</div>', unsafe_allow_html=True)
        coef_df = pd.DataFrame({
            "Fitur": ["Usia", "Lama Rawat", "Gender", "Kondisi Medis", "Tipe Admisi", "Asuransi"],
            "Koefisien": model_reg.coef_
        }).sort_values("Koefisien", ascending=True)
        fig2 = px.bar(coef_df, x="Koefisien", y="Fitur", orientation="h",
                      color="Koefisien", color_continuous_scale="RdBu",
                      template="plotly_white")
        fig2.update_layout(coloraxis_showscale=False, margin=dict(l=0,r=0,t=10,b=0))
        st.plotly_chart(fig2, use_container_width=True)

    # ── Simulator
    st.markdown('<div class="section-header">🧮 Simulator Prediksi Biaya Pasien</div>', unsafe_allow_html=True)
    sc1, sc2, sc3 = st.columns(3)
    with sc1:
        sim_age  = st.slider("Usia Pasien", 1, 100, 45)
        sim_los  = st.slider("Lama Rawat (hari)", 1, 60, 7)
    with sc2:
        sim_gen  = st.selectbox("Gender", ["Male", "Female"])
        sim_cond = st.selectbox("Kondisi Medis", df["Medical Condition"].unique())
    with sc3:
        sim_adm  = st.selectbox("Tipe Admisi", df["Admission Type"].unique())
        sim_ins  = st.selectbox("Asuransi", df["Insurance Provider"].unique())

    # encode simulator input simply with value mapping
    gen_map  = {"Male": 1, "Female": 0}
    cond_map = {v: i for i, v in enumerate(sorted(df["Medical Condition"].unique()))}
    adm_map  = {v: i for i, v in enumerate(sorted(df["Admission Type"].unique()))}
    ins_map  = {v: i for i, v in enumerate(sorted(df["Insurance Provider"].unique()))}

    X_sim = np.array([[sim_age, sim_los,
                        gen_map[sim_gen],
                        cond_map[sim_cond],
                        adm_map[sim_adm],
                        ins_map[sim_ins]]])

    # retrain with same encoding for simulator consistency
    @st.cache_data
    def train_reg_clean(data):
        d = data.copy()
        for col, mp in [("Gender", {"Male":1,"Female":0}),
                         ("Medical Condition", {v:i for i,v in enumerate(sorted(data["Medical Condition"].unique()))}),
                         ("Admission Type", {v:i for i,v in enumerate(sorted(data["Admission Type"].unique()))}),
                         ("Insurance Provider", {v:i for i,v in enumerate(sorted(data["Insurance Provider"].unique()))})]:
            d[col+"_enc"] = d[col].map(mp)
        feats = ["Age","Length of Stay","Gender_enc","Medical Condition_enc","Admission Type_enc","Insurance Provider_enc"]
        X = d[feats].dropna()
        y = d.loc[X.index,"Billing Amount"]
        m = LinearRegression().fit(X, y)
        return m

    m2 = train_reg_clean(df_f)
    pred_cost = m2.predict(X_sim)[0]

    st.markdown(f"""
    <div style="background:#e3f2fd;border-radius:10px;padding:1.2rem;text-align:center;margin-top:0.5rem">
        <div style="font-size:1rem;color:#5a7a9a">Estimasi Biaya Perawatan</div>
        <div style="font-size:2.5rem;font-weight:700;color:#0d47a1">${pred_cost:,.2f}</div>
    </div>""", unsafe_allow_html=True)

    st.markdown("""
    <div class="insight-box">
    💡 <b>Insight Pengambilan Keputusan:</b> Lama rawat inap adalah faktor paling berpengaruh terhadap
    biaya. Manajemen RS dapat menggunakan prediksi ini untuk estimasi anggaran awal dan
    optimasi jadwal keluar pasien demi efisiensi biaya.
    </div>""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 3 — KLASIFIKASI
# ══════════════════════════════════════════════════════════════════════════════
elif page == "🎯 Klasifikasi — Prediksi Hasil Tes":
    st.markdown('<div class="main-title">🎯 Rancangan 2: Klasifikasi</div>', unsafe_allow_html=True)
    st.markdown('<div class="subtitle">Prediksi Hasil Tes Pasien (Normal / Abnormal / Inconclusive)</div>', unsafe_allow_html=True)

    st.markdown("""
    <div class="algo-card">
        <h4>🔧 Algoritma: Random Forest Classifier</h4>
        <p><b>Kolom Input (Fitur):</b> Age, Gender, Medical Condition, Admission Type, Billing Amount, Length of Stay, Medication<br>
        <b>Kolom Target:</b> Test Results (Normal / Abnormal / Inconclusive)<br>
        <b>Cara Kerja:</b> Random Forest membangun banyak pohon keputusan dari subset data dan fitur secara acak,
        lalu menggabungkan hasilnya (voting mayoritas) untuk klasifikasi akhir. Robust terhadap overfitting.<br>
        <b>Fungsi Pengambilan Keputusan:</b> Dokter dan perawat dapat mendapatkan indikasi awal kemungkinan
        hasil tes pasien berdasarkan profil klinis, sehingga tindakan dapat diprioritaskan lebih cepat.</p>
    </div>
    """, unsafe_allow_html=True)

    @st.cache_data
    def train_classification(data):
        d = data.copy()
        enc_map = {}
        for col in ["Gender", "Medical Condition", "Admission Type", "Medication"]:
            le = LabelEncoder()
            d[col+"_enc"] = le.fit_transform(d[col].astype(str))
            enc_map[col] = le
        le_y = LabelEncoder()
        d["Target"] = le_y.fit_transform(d["Test Results"].astype(str))
        feats = ["Age","Gender_enc","Medical Condition_enc","Admission Type_enc",
                 "Billing Amount","Length of Stay","Medication_enc"]
        X = d[feats].dropna()
        y = d.loc[X.index,"Target"]
        X_tr,X_te,y_tr,y_te = train_test_split(X,y,test_size=0.2,random_state=42,stratify=y)
        model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
        model.fit(X_tr, y_tr)
        y_pred = model.predict(X_te)
        return model, X_te, y_te, y_pred, feats, le_y, enc_map

    model_clf, X_te, y_te, y_pred, feats, le_y, enc_map = train_classification(df_f)

    acc = accuracy_score(y_te, y_pred)
    labels = le_y.classes_

    c1, c2, c3 = st.columns(3)
    c1.markdown(f'<div class="metric-card"><div class="val">{acc*100:.1f}%</div><div class="lbl">Akurasi</div></div>', unsafe_allow_html=True)
    c2.markdown(f'<div class="metric-card"><div class="val">{len(labels)}</div><div class="lbl">Kelas Target</div></div>', unsafe_allow_html=True)
    c3.markdown(f'<div class="metric-card"><div class="val">{len(X_te):,}</div><div class="lbl">Data Uji</div></div>', unsafe_allow_html=True)

    st.markdown("")
    col1, col2 = st.columns(2)

    with col1:
        st.markdown('<div class="section-header">Confusion Matrix</div>', unsafe_allow_html=True)
        cm = confusion_matrix(y_te, y_pred)
        fig = px.imshow(cm, text_auto=True,
                        x=list(labels), y=list(labels),
                        color_continuous_scale="Blues",
                        labels=dict(x="Prediksi", y="Aktual"),
                        template="plotly_white")
        fig.update_layout(margin=dict(l=0,r=0,t=10,b=0))
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.markdown('<div class="section-header">Pentingnya Fitur</div>', unsafe_allow_html=True)
        feat_labels = ["Usia","Gender","Kondisi Medis","Tipe Admisi","Biaya","Lama Rawat","Obat"]
        fi_df = pd.DataFrame({
            "Fitur": feat_labels,
            "Importance": model_clf.feature_importances_
        }).sort_values("Importance", ascending=True)
        fig2 = px.bar(fi_df, x="Importance", y="Fitur", orientation="h",
                      color="Importance", color_continuous_scale="Blues",
                      template="plotly_white")
        fig2.update_layout(coloraxis_showscale=False, margin=dict(l=0,r=0,t=10,b=0))
        st.plotly_chart(fig2, use_container_width=True)

    # Simulator
    st.markdown('<div class="section-header">🧮 Simulator Prediksi Hasil Tes</div>', unsafe_allow_html=True)
    sc1, sc2, sc3 = st.columns(3)
    with sc1:
        s_age   = st.slider("Usia", 1, 100, 45)
        s_bill  = st.number_input("Billing Amount ($)", 500, 60000, 25000)
    with sc2:
        s_gen  = st.selectbox("Gender", ["Male","Female"])
        s_cond = st.selectbox("Kondisi Medis", sorted(df["Medical Condition"].unique()))
    with sc3:
        s_adm  = st.selectbox("Tipe Admisi", sorted(df["Admission Type"].unique()))
        s_los  = st.slider("Lama Rawat (hari)", 1, 60, 7)
        s_med  = st.selectbox("Obat", sorted(df["Medication"].unique()))

    def safe_encode(le, val):
        classes = list(le.classes_)
        return classes.index(val) if val in classes else 0

    X_clf_sim = np.array([[
        s_age,
        safe_encode(enc_map["Gender"], s_gen),
        safe_encode(enc_map["Medical Condition"], s_cond),
        safe_encode(enc_map["Admission Type"], s_adm),
        s_bill, s_los,
        safe_encode(enc_map["Medication"], s_med)
    ]])

    proba = model_clf.predict_proba(X_clf_sim)[0]
    pred_class = le_y.inverse_transform([np.argmax(proba)])[0]

    color_map = {"Normal": "#4CAF50", "Abnormal": "#F44336", "Inconclusive": "#FF9800"}
    bg_color = color_map.get(pred_class, "#2196F3")

    st.markdown(f"""
    <div style="background:{bg_color}22;border:2px solid {bg_color};border-radius:10px;
                padding:1.2rem;text-align:center;margin-top:0.5rem">
        <div style="font-size:1rem;color:#5a5a5a">Prediksi Hasil Tes</div>
        <div style="font-size:2.2rem;font-weight:700;color:{bg_color}">{pred_class}</div>
    </div>""", unsafe_allow_html=True)

    prob_df = pd.DataFrame({"Kelas": le_y.classes_, "Probabilitas": proba})
    fig3 = px.bar(prob_df, x="Kelas", y="Probabilitas", color="Kelas",
                  color_discrete_map=color_map, template="plotly_white",
                  text_auto=".1%")
    fig3.update_layout(showlegend=False, margin=dict(l=0,r=0,t=10,b=0))
    st.plotly_chart(fig3, use_container_width=True)

    st.markdown("""
    <div class="insight-box">
    💡 <b>Insight Pengambilan Keputusan:</b> Biaya perawatan dan lama rawat inap menjadi indikator
    paling penting dalam memprediksi hasil tes. Hasil "Abnormal" dapat menjadi sinyal untuk
    tindak lanjut lebih intensif, membantu dokter memprioritaskan pasien yang berisiko tinggi.
    </div>""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 4 — CLUSTERING
# ══════════════════════════════════════════════════════════════════════════════
elif page == "🔵 Clustering — Segmentasi Pasien":
    st.markdown('<div class="main-title">🔵 Rancangan 3: Clustering</div>', unsafe_allow_html=True)
    st.markdown('<div class="subtitle">Segmentasi Pasien dengan K-Means Clustering</div>', unsafe_allow_html=True)

    st.markdown("""
    <div class="algo-card">
        <h4>🔧 Algoritma: K-Means Clustering</h4>
        <p><b>Kolom yang Digunakan:</b> Age, Billing Amount, Length of Stay<br>
        <b>Cara Kerja:</b> K-Means mengelompokkan pasien ke dalam K cluster berdasarkan kemiripan
        nilai fitur numerik. Setiap cluster memiliki centroid (titik pusat). Pasien dimasukkan ke
        cluster dengan centroid terdekat. Iterasi berlanjut hingga posisi centroid stabil.<br>
        <b>Fungsi Pengambilan Keputusan:</b> Manajemen RS dan tim medis dapat memahami segmen pasien
        yang berbeda — misalnya pasien muda dengan biaya rendah vs pasien lanjut usia dengan biaya
        tinggi — untuk merancang layanan, paket asuransi, dan alokasi sumber daya yang tepat sasaran.</p>
    </div>
    """, unsafe_allow_html=True)

    n_clusters = st.slider("Jumlah Cluster (K)", min_value=2, max_value=6, value=3)

    @st.cache_data
    def run_kmeans(data, k):
        d = data[["Age","Billing Amount","Length of Stay"]].dropna().copy()
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(d)
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        d["Cluster"] = km.fit_predict(X_scaled).astype(str)
        centers = scaler.inverse_transform(km.cluster_centers_)
        return d, centers

    df_clust, centers = run_kmeans(df_f, n_clusters)

    # Merge cluster label back to original
    df_c = df_f[["Age","Billing Amount","Length of Stay","Medical Condition","Gender","Admission Type"]].copy()
    df_c = df_c.dropna(subset=["Age","Billing Amount","Length of Stay"])
    df_c["Cluster"] = df_clust["Cluster"].values[:len(df_c)]

    # Profile
    cluster_profile = df_c.groupby("Cluster").agg(
        Jumlah_Pasien=("Age","count"),
        Rata_Usia=("Age","mean"),
        Rata_Biaya=("Billing Amount","mean"),
        Rata_Rawat=("Length of Stay","mean")
    ).round(1).reset_index()

    st.markdown('<div class="section-header">Profil Cluster</div>', unsafe_allow_html=True)
    st.dataframe(cluster_profile.rename(columns={
        "Cluster":"Cluster","Jumlah_Pasien":"Jumlah Pasien",
        "Rata_Usia":"Rata-rata Usia","Rata_Biaya":"Rata-rata Biaya ($)",
        "Rata_Rawat":"Rata-rata Rawat (hari)"
    }), use_container_width=True, hide_index=True)

    col1, col2 = st.columns(2)
    with col1:
        st.markdown('<div class="section-header">Cluster: Usia vs Biaya</div>', unsafe_allow_html=True)
        fig = px.scatter(df_c.sample(min(3000,len(df_c))), x="Age", y="Billing Amount",
                         color="Cluster", opacity=0.6,
                         template="plotly_white",
                         labels={"Age":"Usia","Billing Amount":"Biaya ($)"},
                         color_discrete_sequence=px.colors.qualitative.Bold)
        # add centroids
        for i, c in enumerate(centers):
            fig.add_trace(go.Scatter(x=[c[0]], y=[c[1]], mode="markers",
                                     marker=dict(size=18, symbol="x", color="black", line_width=2),
                                     name=f"Centroid {i}", showlegend=False))
        fig.update_layout(margin=dict(l=0,r=0,t=10,b=0))
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.markdown('<div class="section-header">Cluster: Lama Rawat vs Biaya</div>', unsafe_allow_html=True)
        fig2 = px.scatter(df_c.sample(min(3000,len(df_c))), x="Length of Stay", y="Billing Amount",
                          color="Cluster", opacity=0.6,
                          template="plotly_white",
                          labels={"Length of Stay":"Lama Rawat (hari)","Billing Amount":"Biaya ($)"},
                          color_discrete_sequence=px.colors.qualitative.Bold)
        fig2.update_layout(margin=dict(l=0,r=0,t=10,b=0))
        st.plotly_chart(fig2, use_container_width=True)

    st.markdown('<div class="section-header">Distribusi Kondisi Medis per Cluster</div>', unsafe_allow_html=True)
    cond_clust = df_c.groupby(["Cluster","Medical Condition"]).size().reset_index(name="Jumlah")
    fig3 = px.bar(cond_clust, x="Cluster", y="Jumlah", color="Medical Condition",
                  barmode="group", template="plotly_white",
                  color_discrete_sequence=px.colors.qualitative.Pastel)
    fig3.update_layout(margin=dict(l=0,r=0,t=10,b=0))
    st.plotly_chart(fig3, use_container_width=True)

    st.markdown("""
    <div class="insight-box">
    💡 <b>Insight Pengambilan Keputusan:</b> Segmentasi pasien memungkinkan RS merancang
    program layanan yang lebih personal. Cluster dengan biaya dan lama rawat tinggi bisa
    diprioritaskan untuk program manajemen penyakit kronis, sedangkan cluster biaya rendah
    dapat menjadi target program preventif dan promosi kesehatan.
    </div>""", unsafe_allow_html=True)

# Footer
st.markdown("---")
st.markdown(
    "<div style='text-align:center;color:#9ab;font-size:0.8rem'>"
    "Healthcare Analytics Dashboard · Data Mining: Regresi, Klasifikasi, Clustering"
    "</div>",
    unsafe_allow_html=True
)