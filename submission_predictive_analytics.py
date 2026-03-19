# -*- coding: utf-8 -*-
"""
Proyek Predictive Analytics - Prediksi Penyakit Jantung
Nama: Kendrick
Dataset: Heart Disease Dataset (Kaggle)
"""


# Mengimport seluruh library python yang diperlukan dalam pengembangan proyek

import os
import random
import textwrap
import warnings
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from xgboost import XGBClassifier
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score, precision_score,
                             recall_score)

warnings.filterwarnings('ignore')



# Mengambil dataset Heart Disease.
# Dataset ini ada di Kaggle dan berisi 1025 sampel data pasien dengan 14 atribut klinis.
# Link: https://www.kaggle.com/datasets/johnsmith88/heart-disease-dataset

df_heart = pd.read_csv('heart.csv')

# Menampilkan ukuran dataset dan 5 baris pertama
print("=" * 60)
print("INFORMASI DATASET")
print("=" * 60)
print(f"Ukuran dataset: {df_heart.shape[0]} baris x {df_heart.shape[1]} kolom")
print(f"\n5 Baris pertama dataset:")
print(df_heart.head())

# Exploratory Data Analysis (EDA)

# C.1 Deskripsi Variabel

# Menampilkan informasi tipe data setiap kolom
print("\n" + "=" * 60)
print("INFORMASI TIPE DATA")
print("=" * 60)
print(df_heart.info())

# Menampilkan statistik deskriptif
print("\n" + "=" * 60)
print("STATISTIK DESKRIPTIF")
print("=" * 60)
print(df_heart.describe())

# C.2 Menangani Missing Value
# Mengecek apakah ada nilai kosong pada dataset
print("\n" + "=" * 60)
print("CEK MISSING VALUE")
print("=" * 60)
missing_values = pd.DataFrame({
    'Jumlah Nilai Kosong': df_heart.isna().sum(),
    'Persentase (%)': (df_heart.isna().sum() / len(df_heart) * 100).round(2)
})
print(missing_values)
print("\nKesimpulan: Tidak ada missing value pada dataset.")

# C.3 Memeriksa Duplikasi Data

print("\n" + "=" * 60)
print("CEK DUPLIKASI DATA")
print("=" * 60)
jumlah_duplikat = df_heart.duplicated().sum()
print(f"Jumlah data duplikat: {jumlah_duplikat}")

# Menghapus data duplikat jika ada
if jumlah_duplikat > 0:
    df_heart = df_heart.drop_duplicates()
    print(f"Data setelah penghapusan duplikat: {df_heart.shape[0]} baris x {df_heart.shape[1]} kolom")
else:
    print("Tidak ada data duplikat.")

# C.4 Konversi Variabel untuk Visualisasi

# Membuat salinan dataframe untuk keperluan visualisasi
# agar data asli tetap dalam format numerik
df_visual = df_heart.copy()

# Mapping nilai numerik ke label deskriptif
df_visual['sex'] = df_visual['sex'].map({0: 'Perempuan', 1: 'Laki-laki'})
df_visual['cp'] = df_visual['cp'].map({
    0: 'Typical Angina',
    1: 'Atypical Angina',
    2: 'Non-anginal Pain',
    3: 'Asymptomatic'
})
df_visual['fbs'] = df_visual['fbs'].map({0: 'Tidak (<=120)', 1: 'Ya (>120)'})
df_visual['restecg'] = df_visual['restecg'].map({
    0: 'Normal',
    1: 'ST-T Abnormal',
    2: 'LV Hypertrophy'
})
df_visual['exang'] = df_visual['exang'].map({0: 'Tidak', 1: 'Ya'})
df_visual['slope'] = df_visual['slope'].map({
    0: 'Upsloping',
    1: 'Flat',
    2: 'Downsloping'
})
df_visual['thal'] = df_visual['thal'].map({
    0: 'Normal',
    1: 'Fixed Defect',
    2: 'Reversible Defect'
})
df_visual['target'] = df_visual['target'].map({0: 'Tidak Sakit', 1: 'Sakit Jantung'})

# C.5 Univariate Analysis

# Mendefinisikan kolom numerik dan kategorikal
kolom_numerik = ['age', 'trestbps', 'chol', 'thalach', 'oldpeak']
kolom_kategorikal = ['sex', 'cp', 'fbs', 'restecg', 'exang', 'slope', 'ca', 'thal', 'target']

keterangan_kategorikal = [
    'Jenis Kelamin', 'Tipe Nyeri Dada', 'Gula Darah Puasa',
    'Hasil ECG Istirahat', 'Angina Latihan', 'Kemiringan ST',
    'Jumlah Pembuluh Besar', 'Thalassemia', 'Status Penyakit Jantung'
]

# Grafik Distribusi Fitur Kategorikal
print("\n" + "=" * 60)
print("UNIVARIATE ANALYSIS - FITUR KATEGORIKAL")
print("=" * 60)

fig, axes = plt.subplots(3, 3, figsize=(18, 16))
axes = axes.flatten()

for i, kolom in enumerate(kolom_kategorikal):
    unique_values = df_visual[kolom].nunique()
    palette = sns.color_palette("husl", unique_values)
    sns.countplot(x=kolom, data=df_visual, ax=axes[i], hue=kolom, palette=palette, legend=False)

    judul = "\n".join(textwrap.wrap(f"Distribusi {keterangan_kategorikal[i]}", width=30))
    axes[i].set_title(judul, fontsize=12, fontweight='bold')
    axes[i].tick_params(axis="x", labelrotation=45)
    axes[i].set_xlabel("")
    axes[i].set_ylabel("Jumlah")

plt.tight_layout()
plt.savefig('output/01_univariate_kategorikal.png', dpi=150, bbox_inches='tight')
plt.show()
print("Grafik distribusi fitur kategorikal berhasil disimpan.")

# Interpretasi:
# 1. Jenis Kelamin: Mayoritas pasien berjenis kelamin laki-laki
# 2. Tipe Nyeri Dada: Asymptomatic mendominasi
# 3. Gula Darah Puasa: Mayoritas pasien tidak memiliki gula darah tinggi
# 4. Hasil ECG: Normal dan ST-T Abnormal hampir seimbang
# 5. Angina Latihan: Mayoritas pasien tidak mengalami angina saat berolahraga
# 6. Kemiringan ST: Flat slope paling banyak
# 7. Pembuluh Besar: Mayoritas 0 (tidak ada penyumbatan)
# 8. Thalassemia: Reversible Defect dan Normal hampir seimbang
# 9. Target: Distribusi tidak sakit lebih banyak dari sakit jantung

#  Grafik Distribusi Fitur Numerikal (Histogram) 
print("\n" + "=" * 60)
print("UNIVARIATE ANALYSIS - FITUR NUMERIKAL")
print("=" * 60)

keterangan_numerik = ['Usia (Tahun)', 'Tekanan Darah Istirahat (mmHg)',
                      'Kolesterol (mg/dl)', 'Detak Jantung Maks (bpm)',
                      'ST Depression (oldpeak)']

fig, axes = plt.subplots(2, 3, figsize=(18, 10))
axes = axes.flatten()

for i, kolom in enumerate(kolom_numerik):
    sns.histplot(data=df_heart, x=kolom, kde=True, ax=axes[i], color=sns.color_palette("husl", 5)[i])
    judul = "\n".join(textwrap.wrap(f"Distribusi {keterangan_numerik[i]}", width=30))
    axes[i].set_title(judul, fontsize=12, fontweight='bold')
    axes[i].set_xlabel(keterangan_numerik[i])
    axes[i].set_ylabel("Frekuensi")

# Hapus subplot kosong
axes[5].set_visible(False)

plt.tight_layout()
plt.savefig('output/02_univariate_numerikal.png', dpi=150, bbox_inches='tight')
plt.show()
print("Grafik distribusi fitur numerikal berhasil disimpan.")

# Interpretasi:
# 1. Usia: Distribusi cukup normal, mayoritas 45-65 tahun
# 2. Tekanan Darah: Distribusi normal, rata-rata sekitar 130 mmHg
# 3. Kolesterol: Distribusi normal, rata-rata sekitar 246 mg/dl
# 4. Detak Jantung Max: Distribusi normal, rata-rata sekitar 149 bpm
# 5. ST Depression: Distribusi right-skewed, mayoritas bernilai rendah

#  Boxplot untuk deteksi outlier 
fig, axes = plt.subplots(1, 5, figsize=(20, 5))

for i, kolom in enumerate(kolom_numerik):
    sns.boxplot(x=df_heart[kolom], ax=axes[i], color=sns.color_palette("pastel")[i])
    axes[i].set_title(f'Boxplot {kolom}', fontsize=11, fontweight='bold')

plt.tight_layout()
plt.savefig('output/03_boxplot_numerikal.png', dpi=150, bbox_inches='tight')
plt.show()
print("Boxplot fitur numerikal berhasil disimpan.")

#  Distribusi Target (Pie Chart) 
target_counts = df_visual['target'].value_counts()
plt.figure(figsize=(7, 7))
plt.pie(target_counts.values, labels=target_counts.index,
        autopct='%1.1f%%', startangle=140,
        colors=['#2ecc71', '#e74c3c'], radius=0.8,
        textprops={'fontsize': 12})
plt.title("Distribusi Status Penyakit Jantung", fontsize=14, fontweight='bold')
plt.legend(loc="upper right")
plt.savefig('output/04_pie_target.png', dpi=150, bbox_inches='tight')
plt.show()
print("Pie chart target berhasil disimpan.")

# C.6 Multivariate Analysis

print("\n" + "=" * 60)
print("MULTIVARIATE ANALYSIS")
print("=" * 60)

#  1. Usia vs Detak Jantung Max berdasarkan Target 
plt.figure(figsize=(10, 6))
colors = {0: '#2ecc71', 1: '#e74c3c'}
for label, color in colors.items():
    subset = df_heart[df_heart['target'] == label]
    lbl = 'Tidak Sakit' if label == 0 else 'Sakit Jantung'
    plt.scatter(subset['age'], subset['thalach'], alpha=0.6, c=color, label=lbl, edgecolors='w', s=50)

plt.title("Hubungan Usia dan Detak Jantung Maksimum", fontsize=14, fontweight='bold')
plt.xlabel("Usia (Tahun)", fontsize=12)
plt.ylabel("Detak Jantung Maksimum (bpm)", fontsize=12)
plt.legend()
plt.grid(alpha=0.3)
plt.savefig('output/05_scatter_age_thalach.png', dpi=150, bbox_inches='tight')
plt.show()

# Interpretasi: Pasien sakit jantung cenderung memiliki detak jantung max yang lebih rendah, terutama pada usia yang lebih tua.

#  2. Tipe Nyeri Dada vs Target 
plt.figure(figsize=(8, 6))
grade_order = ['Typical Angina', 'Atypical Angina', 'Non-anginal Pain', 'Asymptomatic']
sns.countplot(x='cp', data=df_visual, hue='target', order=grade_order)
plt.title("Pengaruh Tipe Nyeri Dada terhadap Penyakit Jantung", fontsize=14, fontweight='bold')
plt.xlabel("Tipe Nyeri Dada")
plt.ylabel("Jumlah")
plt.xticks(rotation=45)
plt.savefig('output/06_cp_vs_target.png', dpi=150, bbox_inches='tight')
plt.show()

# Interpretasi: Pasien dengan nyeri dada tipe Asymptomatic memiliki proporsi tertinggi terkena penyakit jantung.

#  3. Jenis Kelamin vs Target 
plt.figure(figsize=(8, 6))
sns.countplot(x='sex', data=df_visual, hue='target')
plt.title("Pengaruh Jenis Kelamin terhadap Penyakit Jantung", fontsize=14, fontweight='bold')
plt.xlabel("Jenis Kelamin")
plt.ylabel("Jumlah")
plt.savefig('output/07_sex_vs_target.png', dpi=150, bbox_inches='tight')
plt.show()

# Interpretasi: Laki-laki memiliki proporsi penyakit jantung yang lebih tinggi dibandingkan perempuan.

#  4. Kolesterol vs Target (Boxplot) 
plt.figure(figsize=(8, 6))
sns.boxplot(x='target', y='chol', data=df_visual, palette=['#2ecc71', '#e74c3c'])
plt.title("Distribusi Kolesterol berdasarkan Status Penyakit Jantung", fontsize=14, fontweight='bold')
plt.xlabel("Status Penyakit Jantung")
plt.ylabel("Kolesterol (mg/dl)")
plt.savefig('output/08_chol_vs_target.png', dpi=150, bbox_inches='tight')
plt.show()

# Interpretasi: Distribusi kolesterol antara pasien sakit dan tidak sakit cukup mirip, menunjukkan kolesterol saja bukan indikator kuat.

#  5. Exercise Angina vs Target
plt.figure(figsize=(8, 6))
sns.countplot(x='exang', data=df_visual, hue='target')
plt.title("Pengaruh Angina saat Latihan terhadap Penyakit Jantung", fontsize=14, fontweight='bold')
plt.xlabel("Angina saat Latihan")
plt.ylabel("Jumlah")
plt.savefig('output/09_exang_vs_target.png', dpi=150, bbox_inches='tight')
plt.show()

# Interpretasi: Pasien yang mengalami angina saat berolahraga memiliki risiko penyakit jantung yang jauh lebih tinggi.

# 6. Heatmap Korelasi
plt.figure(figsize=(12, 10))
correlation_matrix = df_heart.corr()
mask = np.triu(np.ones_like(correlation_matrix, dtype=bool))
sns.heatmap(correlation_matrix, annot=True, fmt=".2f", cmap="coolwarm",
            mask=mask, linewidths=0.5, vmin=-1, vmax=1,
            square=True, cbar_kws={"shrink": 0.8})
plt.title("Matriks Korelasi Antar Variabel", fontsize=14, fontweight='bold')
plt.savefig('output/10_heatmap_korelasi.png', dpi=150, bbox_inches='tight')
plt.show()

print("\nInterpretasi Korelasi terhadap Target:")
target_corr = correlation_matrix['target'].drop('target').sort_values(ascending=False)
for col, val in target_corr.items():
    direction = "positif" if val > 0 else "negatif"
    strength = "kuat" if abs(val) > 0.3 else "sedang" if abs(val) > 0.15 else "lemah"
    print(f"  {col}: {val:.3f} (korelasi {direction} {strength})")

# --- 7. Scatter plot fitur berkorelasi kuat ---
fig, axes = plt.subplots(1, 2, figsize=(16, 6))

# oldpeak vs target
sns.boxplot(x='target', y='oldpeak', data=df_visual, ax=axes[0],
            palette=['#2ecc71', '#e74c3c'])
axes[0].set_title("ST Depression vs Penyakit Jantung", fontsize=12, fontweight='bold')
axes[0].set_xlabel("Status Penyakit Jantung")
axes[0].set_ylabel("ST Depression (oldpeak)")

# thalach vs target
sns.boxplot(x='target', y='thalach', data=df_visual, ax=axes[1],
            palette=['#2ecc71', '#e74c3c'])
axes[1].set_title("Detak Jantung Max vs Penyakit Jantung", fontsize=12, fontweight='bold')
axes[1].set_xlabel("Status Penyakit Jantung")
axes[1].set_ylabel("Detak Jantung Maksimum (bpm)")

plt.tight_layout()
plt.savefig('output/11_korelasi_kuat_vs_target.png', dpi=150, bbox_inches='tight')
plt.show()

# Data Preparation

print("\n" + "=" * 60)
print("DATA PREPARATION")
print("=" * 60)

# D.1 Menangani Outlier dengan IQR Method

print("\n--- Penanganan Outlier ---")
print(f"Jumlah data sebelum penanganan outlier: {df_heart.shape[0]}")

kolom_outlier = ['trestbps', 'chol', 'thalach', 'oldpeak']

for col in kolom_outlier:
    Q1 = df_heart[col].quantile(0.25)
    Q3 = df_heart[col].quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR
    before = len(df_heart)
    df_heart = df_heart[(df_heart[col] >= lower_bound) & (df_heart[col] <= upper_bound)]
    after = len(df_heart)
    removed = before - after
    if removed > 0:
        print(f"  {col}: {removed} outlier dihapus (batas: {lower_bound:.1f} - {upper_bound:.1f})")

print(f"Jumlah data setelah penanganan outlier: {df_heart.shape[0]}")

# D.2 Feature Selection

# Tidak ada kolom ID yang perlu dibuang pada dataset ini.
# Semua fitur adalah fitur klinis yang relevan.

print(f"\nFitur yang digunakan: {list(df_heart.columns[:-1])}")
print(f"Target: {df_heart.columns[-1]}")

# D.3 Standardisasi Fitur Numerik

print("\n--- Standardisasi Fitur Numerik ---")

scaler = StandardScaler()
fitur_scaled = ['age', 'trestbps', 'chol', 'thalach', 'oldpeak']

df_heart_processed = df_heart.copy()
df_heart_processed[fitur_scaled] = scaler.fit_transform(df_heart[fitur_scaled])

print(f"Fitur yang di-standardisasi: {fitur_scaled}")
print("\nContoh data setelah standardisasi (5 baris pertama):")
print(df_heart_processed.head())

# D.4 Train-Test Split

print("\n--- Train-Test Split ---")

X = df_heart_processed.drop('target', axis=1)
y = df_heart_processed['target']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, shuffle=True, random_state=42
)

print(f"Ukuran X_train: {X_train.shape}")
print(f"Ukuran X_test : {X_test.shape}")
print(f"Ukuran y_train: {y_train.shape}")
print(f"Ukuran y_test : {y_test.shape}")

print(f"\nDistribusi target pada data training:")
print(y_train.value_counts())
print(f"\nDistribusi target pada data testing:")
print(y_test.value_counts())

# E. Model Development

print("\n" + "=" * 60)
print("MODEL DEVELOPMENT")
print("=" * 60)

# E.1 Random Forest

print("\n--- 1. Random Forest ---")
# Parameter:
# - n_estimators=200: Jumlah pohon keputusan
# - criterion="entropy": Menggunakan Information Gain untuk splitting
# - max_depth=10: Kedalaman maksimum pohon
# - random_state=42: Untuk reprodusibilitas

model_rf = RandomForestClassifier(
    n_estimators=200, criterion="entropy",
    max_depth=10, random_state=42
)
model_rf.fit(X_train, y_train)
y_pred_rf = model_rf.predict(X_test)
acc_rf = accuracy_score(y_test, y_pred_rf)
f1_rf = f1_score(y_test, y_pred_rf, average='weighted')
print(f"Akurasi: {acc_rf:.4f} ({acc_rf*100:.2f}%)")
print(f"F1-Score: {f1_rf:.4f}")

# E.2 XGBoost

print("\n--- 2. XGBoost ---")
# Parameter:
# - max_depth=6: Kedalaman maksimum pohon
# - n_estimators=150: Jumlah boosting rounds
# - learning_rate=0.1: Laju pembelajaran
# - random_state=42: Untuk reprodusibilitas

model_xgb = XGBClassifier(
    max_depth=6, n_estimators=150,
    learning_rate=0.1, random_state=42,
    use_label_encoder=False, eval_metric='logloss'
)
model_xgb.fit(X_train, y_train)
y_pred_xgb = model_xgb.predict(X_test)
acc_xgb = accuracy_score(y_test, y_pred_xgb)
f1_xgb = f1_score(y_test, y_pred_xgb, average='weighted')
print(f"Akurasi: {acc_xgb:.4f} ({acc_xgb*100:.2f}%)")
print(f"F1-Score: {f1_xgb:.4f}")

# E.3 Support Vector Machine (SVM)

print("\n--- 3. Support Vector Machine (SVM) ---")
# Parameter:
# - kernel='rbf': Radial Basis Function kernel untuk data non-linear
# - C=1.0: Parameter regularisasi
# - gamma='scale': Koefisien kernel otomatis
# - random_state=42: Untuk reprodusibilitas

model_svm = SVC(kernel='rbf', C=1.0, gamma='scale', random_state=42)
model_svm.fit(X_train, y_train)
y_pred_svm = model_svm.predict(X_test)
acc_svm = accuracy_score(y_test, y_pred_svm)
f1_svm = f1_score(y_test, y_pred_svm, average='weighted')
print(f"Akurasi: {acc_svm:.4f} ({acc_svm*100:.2f}%)")
print(f"F1-Score: {f1_svm:.4f}")

# E.4 Naive Bayes

print("\n--- 4. Naive Bayes ---")
# Parameter:
# - var_smoothing=1e-9: Menambahkan nilai kecil pada varians
#   untuk menghindari masalah numerik (divisi nol)

model_nb = GaussianNB(var_smoothing=1e-9)
model_nb.fit(X_train, y_train)
y_pred_nb = model_nb.predict(X_test)
acc_nb = accuracy_score(y_test, y_pred_nb)
f1_nb = f1_score(y_test, y_pred_nb, average='weighted')
print(f"Akurasi: {acc_nb:.4f} ({acc_nb*100:.2f}%)")
print(f"F1-Score: {f1_nb:.4f}")

# F. Evaluasi Model

print("\n" + "=" * 60)
print("EVALUASI MODEL")
print("=" * 60)

# F.1 Classification Report

models = {
    'Random Forest': y_pred_rf,
    'XGBoost': y_pred_xgb,
    'SVM': y_pred_svm,
    'Naive Bayes': y_pred_nb
}

nama_target = ['Tidak Sakit (0)', 'Sakit Jantung (1)']

for model_name, y_pred in models.items():
    print(f"\n{'='*50}")
    print(f"Classification Report - {model_name}")
    print('='*50)
    print(classification_report(y_test, y_pred, target_names=nama_target))

# F.2 Confusion Matrix Visualization

fig, axes = plt.subplots(1, 4, figsize=(24, 5))

for i, (model_name, y_pred) in enumerate(models.items()):
    cm = confusion_matrix(y_test, y_pred)
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=nama_target, yticklabels=nama_target,
                ax=axes[i], linewidths=0.5, cbar=True,
                annot_kws={"size": 14})
    axes[i].set_title(f"Confusion Matrix\n{model_name}", fontsize=12, fontweight='bold')
    axes[i].set_xlabel("Predicted", fontsize=10)
    axes[i].set_ylabel("Actual", fontsize=10)
    axes[i].tick_params(axis='both', labelsize=8)

plt.tight_layout()
plt.savefig('output/12_confusion_matrices.png', dpi=150, bbox_inches='tight')
plt.show()
print("\nConfusion matrices berhasil disimpan.")

# F.3 Perbandingan Akurasi Model (Bar Plot)

model_results = {
    'Random Forest': {'accuracy': acc_rf, 'f1_score': f1_rf},
    'XGBoost': {'accuracy': acc_xgb, 'f1_score': f1_xgb},
    'SVM': {'accuracy': acc_svm, 'f1_score': f1_svm},
    'Naive Bayes': {'accuracy': acc_nb, 'f1_score': f1_nb}
}

df_results = pd.DataFrame(model_results).T.reset_index()
df_results.columns = ['Model', 'Accuracy', 'F1-Score']

print("\n" + "=" * 60)
print("RANGKUMAN PERBANDINGAN MODEL")
print("=" * 60)
print(df_results.to_string(index=False))

# Bar plot akurasi
fig, axes = plt.subplots(1, 2, figsize=(16, 6))

# Akurasi
colors_acc = ['#3498db', '#e74c3c', '#2ecc71', '#f39c12']
bars1 = axes[0].bar(df_results['Model'], df_results['Accuracy'], color=colors_acc, edgecolor='white')
for bar in bars1:
    axes[0].annotate(f'{bar.get_height():.4f}',
                     (bar.get_x() + bar.get_width()/2., bar.get_height()),
                     ha='center', va='bottom', fontsize=11, fontweight='bold')
axes[0].set_title('Perbandingan Akurasi Model', fontsize=14, fontweight='bold')
axes[0].set_ylabel('Akurasi')
axes[0].set_ylim(0, 1.05)
axes[0].tick_params(axis='x', rotation=30)

# F1-Score
bars2 = axes[1].bar(df_results['Model'], df_results['F1-Score'], color=colors_acc, edgecolor='white')
for bar in bars2:
    axes[1].annotate(f'{bar.get_height():.4f}',
                     (bar.get_x() + bar.get_width()/2., bar.get_height()),
                     ha='center', va='bottom', fontsize=11, fontweight='bold')
axes[1].set_title('Perbandingan F1-Score Model', fontsize=14, fontweight='bold')
axes[1].set_ylabel('F1-Score')
axes[1].set_ylim(0, 1.05)
axes[1].tick_params(axis='x', rotation=30)

plt.tight_layout()
plt.savefig('output/13_perbandingan_model.png', dpi=150, bbox_inches='tight')
plt.show()
print("\nGrafik perbandingan model berhasil disimpan.")

# F.4 Feature Importance (Random Forest)

feature_importance = pd.DataFrame({
    'Fitur': X_train.columns,
    'Importance': model_rf.feature_importances_
}).sort_values('Importance', ascending=True)

plt.figure(figsize=(10, 6))
plt.barh(feature_importance['Fitur'], feature_importance['Importance'], color='#3498db')
plt.title("Feature Importance (Random Forest)", fontsize=14, fontweight='bold')
plt.xlabel("Importance")
plt.ylabel("Fitur")
plt.savefig('output/14_feature_importance.png', dpi=150, bbox_inches='tight')
plt.show()
print("Feature importance berhasil disimpan.")

# F.5 Kesimpulan

best_model_name = df_results.loc[df_results['Accuracy'].idxmax(), 'Model']
best_accuracy = df_results['Accuracy'].max()
best_f1 = df_results.loc[df_results['Accuracy'].idxmax(), 'F1-Score']

print("\n" + "=" * 60)
print("KESIMPULAN")
print("=" * 60)
print(f"\nModel terbaik: {best_model_name}")
print(f"Akurasi: {best_accuracy:.4f} ({best_accuracy*100:.2f}%)")
print(f"F1-Score: {best_f1:.4f}")
print(f"\nSeluruh proses Predictive Analytics telah selesai!")