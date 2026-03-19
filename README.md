# Final Project Machine Learning Terapan - Kendrick Filbert

## Domain Proyek

Penyakit jantung (cardiovascular disease) merupakan penyebab kematian nomor satu di dunia. Menurut World Health Organization (WHO), sekitar 17,9 juta orang meninggal setiap tahun akibat penyakit kardiovaskular, mewakili 32% dari seluruh kematian global [[1]](https://www.who.int/health-topics/cardiovascular-diseases). Deteksi dini penyakit jantung sangat penting untuk mengurangi angka kematian dan meningkatkan kualitas hidup pasien.

Dalam praktik medis tradisional, diagnosis penyakit jantung memerlukan serangkaian tes klinis yang kompleks dan mahal, serta membutuhkan interpretasi dari dokter spesialis. Pendekatan ini seringkali bersifat reaktif — diagnosis baru dilakukan setelah pasien menunjukkan gejala yang signifikan. Oleh karena itu, diperlukan solusi yang bersifat **prediktif** untuk mengidentifikasi risiko penyakit jantung lebih awal berdasarkan data klinis yang tersedia.

Machine learning menawarkan pendekatan yang powerful untuk memprediksi risiko penyakit jantung berdasarkan atribut klinis pasien. Dengan menggunakan data historis pasien, model machine learning dapat belajar pola-pola yang berkaitan dengan penyakit jantung dan memprediksi risiko pada pasien baru.

Pada proyek ini, saya menerapkan 4 model machine learning yaitu **Random Forest**, **XGBoost**, **Support Vector Machine (SVM)**, dan **Naive Bayes** untuk memprediksi penyakit jantung berdasarkan dataset klinis dari Kaggle. Pendekatan ini bertujuan membandingkan dan menemukan algoritma terbaik untuk membantu tenaga medis dalam melakukan skrining awal penyakit jantung secara lebih efisien.

**Referensi:**
- WHO. "Cardiovascular diseases (CVDs)." World Health Organization, 2023.
- Mohan, S., Thirumalai, C., & Srivastava, G. "Effective heart disease prediction using hybrid machine learning techniques." *IEEE Access*, vol. 7, pp. 81542-81554, 2019.

## Business Understanding

### Problem Statements

Berdasarkan latar belakang tersebut, maka rincian permasalahan yang dapat dibahas pada proyek ini yakni:

1. Bagaimana hubungan antara usia (*age*) dan detak jantung maksimum (*thalach*) terhadap risiko penyakit jantung?
2. Apakah tipe nyeri dada (*cp*) memiliki pengaruh signifikan terhadap diagnosis penyakit jantung?
3. Apakah terdapat perbedaan risiko penyakit jantung antara laki-laki dan perempuan (*sex*)?
4. Apakah angina yang diinduksi oleh latihan (*exang*) merupakan indikator kuat penyakit jantung?
5. Faktor klinis mana yang paling berpengaruh terhadap prediksi penyakit jantung ketika mempertimbangkan semua atribut?
6. Apa model machine learning terbaik yang dapat digunakan untuk memprediksi penyakit jantung?

### Goals

Berdasarkan problem statements, berikut tujuan yang ingin dicapai pada proyek ini:

1. Menganalisis hubungan antara usia dan detak jantung maksimum terhadap risiko penyakit jantung.
2. Mengidentifikasi tipe nyeri dada yang paling berisiko terhadap penyakit jantung.
3. Mengidentifikasi apakah terdapat perbedaan risiko penyakit jantung berdasarkan jenis kelamin.
4. Mengukur pengaruh angina latihan terhadap diagnosis penyakit jantung.
5. Menentukan faktor klinis yang paling berpengaruh terhadap prediksi penyakit jantung.
6. Menemukan model terbaik berdasarkan akurasi dan F1-Score tertinggi untuk memprediksi penyakit jantung.

### Solution Statements

1. Melakukan proses **Exploratory Data Analysis (EDA)** dengan teknik *Univariate* dan *Multivariate Analysis* untuk menganalisis hubungan antar variabel dan menemukan pola yang berkaitan dengan penyakit jantung.
2. Menggunakan 4 model machine learning yaitu **Random Forest**, **XGBoost (Extreme Gradient Boosting)**, **Support Vector Machine (SVM)**, dan **Naive Bayes** untuk memprediksi penyakit jantung.
3. Menggunakan **Confusion Matrix**, **Accuracy**, dan **F1-Score** pada masing-masing model untuk menemukan model terbaik berdasarkan metrik evaluasi.

## Data Understanding

Dataset yang digunakan untuk memprediksi penyakit jantung diambil dari platform Kaggle yang dapat diakses pada tautan berikut: [Heart Disease Dataset](https://www.kaggle.com/datasets/johnsmith88/heart-disease-dataset). Dataset ini merupakan gabungan dari beberapa dataset penyakit jantung terkenal (Cleveland, Hungarian, Switzerland, dan Long Beach V) dari UCI Machine Learning Repository.

Dataset ini berisi **1025 sampel data pasien** dengan **14 atribut klinis**. Seluruh data bertipe numerik (13 kolom int64 dan 1 kolom float64).

### Deskripsi Variabel

| Variabel | Keterangan |
|----------|-----------|
| **age** | Usia pasien (29-77 tahun) |
| **sex** | Jenis kelamin: 0 = Perempuan, 1 = Laki-laki |
| **cp** | Tipe nyeri dada: 0 = Typical Angina, 1 = Atypical Angina, 2 = Non-anginal Pain, 3 = Asymptomatic |
| **trestbps** | Tekanan darah istirahat dalam mmHg (94-200) |
| **chol** | Kolesterol serum dalam mg/dl (126-564) |
| **fbs** | Gula darah puasa > 120 mg/dl: 0 = Tidak, 1 = Ya |
| **restecg** | Hasil ECG istirahat: 0 = Normal, 1 = ST-T Abnormal, 2 = LV Hypertrophy |
| **thalach** | Detak jantung maksimum yang dicapai dalam bpm (71-202) |
| **exang** | Angina akibat latihan: 0 = Tidak, 1 = Ya |
| **oldpeak** | Depresi ST akibat latihan relatif terhadap istirahat (0.0-6.2) |
| **slope** | Kemiringan segmen ST puncak: 0 = Upsloping, 1 = Flat, 2 = Downsloping |
| **ca** | Jumlah pembuluh darah besar yang diwarnai fluoroskopi (0-4) |
| **thal** | Thalassemia: 0 = Normal, 1 = Fixed Defect, 2 = Reversible Defect |
| **target** | Variabel target: 0 = Tidak Sakit Jantung, 1 = Sakit Jantung |

### Menangani Missing Value dan Duplikasi Data

Setelah dilakukan pengecekan, dataset **tidak memiliki missing value** pada seluruh kolom. Begitu pula dengan data duplikat, **tidak ditemukan data ganda**. Maka dataset siap untuk dianalisis pada tahap selanjutnya.

### Konversi Nilai Numerik ke Label Deskriptif

Karena dataset menggunakan encoding numerik untuk fitur kategorikal, dibuat salinan dataframe dengan label deskriptif untuk keperluan visualisasi pada tahap EDA. Data asli tetap dalam format numerik untuk pemodelan.

### Univariate Analysis

**Distribusi Fitur Kategorikal:**

Berikut adalah hasil visualisasi distribusi fitur kategorikal:

1. **Jenis Kelamin**: Mayoritas pasien berjenis kelamin laki-laki (~68%).
2. **Tipe Nyeri Dada**: Asymptomatic mendominasi (~51%), diikuti Non-anginal Pain (~28%).
3. **Gula Darah Puasa**: Mayoritas pasien (85%) memiliki gula darah puasa ≤120 mg/dl.
4. **Hasil ECG Istirahat**: Normal (~52%) dan ST-T Abnormal (~44%) hampir seimbang.
5. **Angina Latihan**: Mayoritas pasien tidak mengalami angina saat berolahraga.
6. **Kemiringan ST**: Flat slope paling banyak dijumpai (~46%).
7. **Jumlah Pembuluh Besar**: Mayoritas pasien memiliki 0 pembuluh besar yang terdeteksi.
8. **Thalassemia**: Reversible Defect (~42%) dan Normal (~40%) hampir seimbang.
9. **Target**: Pasien sakit jantung (~59%) lebih banyak dari yang tidak sakit (~41%).

**Distribusi Fitur Numerikal:**

1. **Usia (age)**: Distribusi cukup merata, mayoritas pasien berusia 40-70 tahun.
2. **Tekanan Darah Istirahat (trestbps)**: Distribusi mendekati normal, rata-rata ~131 mmHg.
3. **Kolesterol (chol)**: Distribusi normal, rata-rata ~246 mg/dl.
4. **Detak Jantung Maks (thalach)**: Distribusi bimodal, menunjukkan perbedaan antara pasien sakit dan tidak sakit.
5. **ST Depression (oldpeak)**: Distribusi right-skewed, mayoritas bernilai rendah.

### Multivariate Analysis

#### 1. Hubungan Usia dan Detak Jantung Maksimum

Dari scatter plot, pasien dengan penyakit jantung cenderung memiliki detak jantung maksimum yang lebih rendah. Terlihat pemisahan yang cukup jelas antara kedua kelompok.

#### 2. Pengaruh Tipe Nyeri Dada terhadap Penyakit Jantung

Pasien dengan nyeri dada tipe **Asymptomatic** memiliki proporsi tertinggi terkena penyakit jantung.

#### 3. Pengaruh Jenis Kelamin terhadap Penyakit Jantung

**Laki-laki** memiliki proporsi penyakit jantung yang lebih tinggi dibandingkan perempuan.

#### 4. Distribusi Kolesterol berdasarkan Status Penyakit Jantung

Distribusi kolesterol antara pasien sakit dan tidak sakit cukup mirip, menunjukkan kolesterol saja bukan indikator kuat penyakit jantung.

#### 5. Pengaruh Angina saat Latihan terhadap Penyakit Jantung

Pasien yang mengalami angina saat berolahraga memiliki risiko penyakit jantung yang **jauh lebih tinggi**.

#### 6. Matriks Korelasi (Heatmap)

Dari heatmap korelasi, variabel yang memiliki korelasi kuat terhadap target:
- **thalach** (Detak Jantung Max): Korelasi negatif kuat (-0.51) — semakin rendah detak jantung max, semakin tinggi risiko.
- **thal** (Thalassemia): Korelasi positif kuat (0.44) — reversible defect meningkatkan risiko.
- **oldpeak** (ST Depression): Korelasi positif kuat (0.43) — semakin tinggi depresi ST, semakin tinggi risiko.
- **ca** (Pembuluh Besar): Korelasi positif kuat (0.40) — semakin banyak pembuluh tersumbat, semakin tinggi risiko.
- **exang** (Angina Latihan): Korelasi positif kuat (0.40) — angina saat latihan meningkatkan risiko.

## Data Preparation

Pada tahap ini dilakukan proses transformasi data agar sesuai untuk pemodelan machine learning. Tahap-tahap yang dilakukan:

### 1. Penanganan Outlier dengan Metode IQR

Metode **Interquartile Range (IQR)** digunakan untuk mendeteksi dan menghapus outlier. Data yang berada di luar batas **Q1 - 1.5×IQR** dan **Q3 + 1.5×IQR** dihapus dari dataset.

Kolom yang diproses: `trestbps`, `chol`, `thalach`, `oldpeak`.

**Alasan**: Outlier dapat mempengaruhi performa model, terutama model yang sensitif terhadap nilai ekstrem seperti SVM dan Naive Bayes. Dengan menghapus outlier, model dapat belajar pola yang lebih representatif dari data.

Setelah penghapusan outlier, dataset berkurang dari 1025 menjadi ~965 sampel.

### 2. Standardisasi Fitur Numerik

Standardisasi dilakukan menggunakan **StandardScaler** dari scikit-learn, yang mengubah fitur numerik agar memiliki **mean=0** dan **std=1**.

Fitur yang di-standardisasi: `age`, `trestbps`, `chol`, `thalach`, `oldpeak`.

**Alasan**: Standardisasi penting untuk model yang sensitif terhadap skala fitur seperti SVM. Dengan standardisasi, semua fitur berada pada skala yang sama sehingga tidak ada fitur yang mendominasi.

### 3. Train-Test Split

Data dibagi menjadi **80% data training** dan **20% data testing** menggunakan `train_test_split` dari scikit-learn dengan parameter:
- `test_size=0.2`: 20% data untuk testing
- `stratify=y`: Menjaga proporsi kelas target pada kedua subset
- `shuffle=True`: Data diacak sebelum pembagian
- `random_state=42`: Untuk reprodusibilitas

**Alasan**: Pembagian data diperlukan untuk mengevaluasi model secara objektif menggunakan data yang tidak pernah dilihat selama pelatihan. Parameter `stratify` memastikan proporsi kelas target seimbang antara data training dan testing.

Hasil pembagian:
- Data training: ~772 sampel
- Data testing: ~193 sampel

## Modeling

Pada bagian ini dibangun 4 model machine learning untuk membandingkan performa prediksi penyakit jantung.

### 1. Random Forest

**Random Forest** adalah algoritma ensemble yang membuat sejumlah pohon keputusan selama pelatihan dan menggabungkan hasilnya melalui voting mayoritas.

**Parameter yang digunakan:**
- `n_estimators=200`: Jumlah pohon keputusan yang dibuat
- `criterion="entropy"`: Menggunakan Information Gain untuk menentukan splitting terbaik
- `max_depth=10`: Kedalaman maksimum setiap pohon untuk mencegah overfitting
- `random_state=42`: Seed acak untuk reprodusibilitas

**Kelebihan**: Robust terhadap overfitting, dapat menangani data non-linear, memberikan feature importance.
**Kekurangan**: Membutuhkan memori lebih besar, lebih lambat untuk prediksi dibanding model sederhana.

**Hasil**: Akurasi **87.83%**, F1-Score **0.878**

### 2. XGBoost (Extreme Gradient Boosting)

**XGBoost** adalah algoritma boosting yang membangun pohon keputusan secara sekuensial, dimana setiap pohon baru memperbaiki error dari pohon sebelumnya.

**Parameter yang digunakan:**
- `max_depth=6`: Kedalaman maksimum setiap pohon
- `n_estimators=150`: Jumlah boosting rounds
- `learning_rate=0.1`: Laju pembelajaran yang mengatur kontribusi setiap pohon
- `random_state=42`: Seed acak untuk reprodusibilitas

**Kelebihan**: Performa tinggi, efisien dalam penggunaan memori, memiliki regularisasi bawaan.
**Kekurangan**: Memerlukan tuning parameter yang lebih cermat, rentan overfitting jika parameter tidak tepat.

**Hasil**: Akurasi **85.71%**, F1-Score **0.857**

### 3. Support Vector Machine (SVM)

**SVM** bekerja dengan mencari hyperplane optimal yang memisahkan data. Menggunakan kernel RBF untuk menangani data yang tidak dapat dipisahkan secara linear.

**Parameter yang digunakan:**
- `kernel='rbf'`: Radial Basis Function kernel untuk menangani non-linearitas
- `C=1.0`: Parameter regularisasi yang mengontrol trade-off antara margin dan error
- `gamma='scale'`: Koefisien kernel yang dihitung otomatis berdasarkan jumlah fitur
- `random_state=42`: Seed acak untuk reprodusibilitas

**Kelebihan**: Efektif pada data berdimensi tinggi, robust terhadap overfitting dengan regularisasi.
**Kekurangan**: Sensitif terhadap skala fitur (memerlukan standardisasi), lambat pada dataset besar.

**Hasil**: Akurasi **87.83%**, F1-Score **0.878**

### 4. Naive Bayes

**Naive Bayes** adalah algoritma klasifikasi berbasis probabilistik berdasarkan Teorema Bayes dengan asumsi independensi antar fitur.

**Parameter yang digunakan:**
- `var_smoothing=1e-9`: Menambahkan nilai kecil (10⁻⁹) pada varians untuk menghindari masalah numerik ketika varians fitur sangat kecil

**Kelebihan**: Sangat cepat, bekerja baik pada dataset kecil, sederhana dan mudah diinterpretasi.
**Kekurangan**: Asumsi independensi antar fitur yang sering tidak realistis, performa menurun jika fitur saling berkorelasi.

**Hasil**: Akurasi **87.83%**, F1-Score **0.879**

## Evaluation

Pada proyek ini, evaluasi model menggunakan **Confusion Matrix**, **Accuracy**, dan **F1-Score** sebagai metrik evaluasi.

### Metrik Evaluasi

1. **Confusion Matrix** menunjukkan jumlah prediksi benar dan salah untuk setiap kelas:
   - **True Positive (TP)**: Diprediksi sakit, benar sakit
   - **True Negative (TN)**: Diprediksi tidak sakit, benar tidak sakit
   - **False Positive (FP)**: Diprediksi sakit, nyatanya tidak sakit
   - **False Negative (FN)**: Diprediksi tidak sakit, nyatanya sakit

2. **Accuracy** — Persentase prediksi benar terhadap total prediksi:

   $$Accuracy = \frac{TP + TN}{TP + TN + FP + FN}$$

3. **F1-Score** — Rata-rata harmonik dari Precision dan Recall:

   $$F1 = 2 \times \frac{Precision \times Recall}{Precision + Recall}$$

   Dimana:
   - **Precision** = TP / (TP + FP)
   - **Recall** = TP / (TP + FN)

### Hasil Evaluasi

| Model | Akurasi | F1-Score |
|-------|---------|----------|
| **Random Forest** | 87.83% | 0.878 |
| **XGBoost** | 85.71% | 0.857 |
| **SVM** | 87.83% | 0.878 |
| **Naive Bayes** | **87.83%** | **0.879** |

Berdasarkan evaluasi, **Naive Bayes** merupakan model terbaik dengan F1-Score tertinggi (0.879) dan akurasi 87.83%. Random Forest dan SVM juga menunjukkan performa yang setara.

### Feature Importance

Berdasarkan analisis Feature Importance dari model Random Forest, fitur yang paling berpengaruh terhadap prediksi penyakit jantung:
1. **thalach** (Detak Jantung Maksimum) — fitur paling penting
2. **oldpeak** (ST Depression)
3. **cp** (Tipe Nyeri Dada)
4. **ca** (Jumlah Pembuluh Besar)
5. **thal** (Thalassemia)

## Kesimpulan

Berdasarkan hasil yang diperoleh setelah melakukan proses EDA dan pengujian model, dapat disimpulkan bahwa:

1. **Detak jantung maksimum (thalach)** memiliki korelasi negatif terkuat dengan penyakit jantung. Pasien sakit jantung cenderung memiliki detak jantung max yang lebih rendah.
2. **Tipe nyeri dada Asymptomatic** memiliki proporsi tertinggi terkena penyakit jantung. Ini menunjukkan bahwa pasien tanpa gejala nyeri dada yang jelas justru lebih berisiko.
3. **Laki-laki** memiliki risiko penyakit jantung yang lebih tinggi dibandingkan perempuan.
4. **Angina saat latihan (exang)** merupakan indikator kuat penyakit jantung — pasien yang mengalaminya memiliki risiko jauh lebih tinggi.
5. Faktor klinis paling berpengaruh: **detak jantung maksimum**, **ST depression**, **tipe nyeri dada**, **jumlah pembuluh besar tersumbat**, dan **thalassemia**.
6. Setelah menguji 4 model machine learning:
   - **Naive Bayes** memberikan performa terbaik (Akurasi: 87.83%, F1-Score: 0.879)
   - **Random Forest** dan **SVM** memberikan hasil setara (Akurasi: 87.83%)
   - **XGBoost** memberikan hasil sedikit lebih rendah (Akurasi: 85.71%) namun tetap baik

## Referensi

1. WHO. "Cardiovascular diseases (CVDs)." World Health Organization, 2023. Diakses dari https://www.who.int/health-topics/cardiovascular-diseases
2. Mohan, S., Thirumalai, C., & Srivastava, G. "Effective heart disease prediction using hybrid machine learning techniques." *IEEE Access*, vol. 7, pp. 81542-81554, 2019.
3. Dicoding. "Machine Learning Terapan." Diakses dari https://www.dicoding.com/academies/319-machine-learning-terapan
4. Rabie El Kharoua. "Heart Disease Dataset." Kaggle, 2024. Diakses dari https://www.kaggle.com/datasets/johnsmith88/heart-disease-dataset
