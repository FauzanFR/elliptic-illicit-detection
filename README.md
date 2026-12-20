# Deteksi Transaksi Bitcoin Ilegal pada Graf Elliptic++ dengan GraphSAGE

Proyek akhir mata kuliah Graf Sains Data, S1 Sains Data, Universitas Negeri Surabaya (Kelompok 8, Kelas 2024-B).

## Ringkasan

Proyek ini mendeteksi transaksi Bitcoin ilegal (illicit) pada graf transaksi **Elliptic++** (klasifikasi node biner: illicit vs licit). Data sangat tidak seimbang (illicit hanya 9,76% dari transaksi berlabel) dan distribusinya berubah antar waktu, sehingga data dibagi secara temporal.

- **Model:** GraphSAGE dua lapis dengan skip connection, MLP pra-proses, dan MLP pasca-proses. Dua bentuk graf diuji: *Directed* (234.355 edge) dan *Undirected* (468.710 edge setelah edge balik ditambahkan).
- **Pembanding (ablation):** MLP tanpa message passing.
- **Imbalance:** weighted cross-entropy; threshold dipilih di data validasi.
- **Evaluasi:** F1 kelas illicit (metrik utama), Precision, Recall, PR-AUC, dan MCC; rata-rata 10 seed; F1 per time step.
- **Dua versi pra-pemrosesan fitur:**
  - **Versi 1:** nilai BTC apa adanya, lalu `log1p`.
  - **Versi 2:** 12 kolom berdenominasi BTC dikalikan 1e8 (satoshi) sebelum `log1p`. Alasannya: `log1p(x)` hampir sama dengan `x` bila `x` sangat kecil (misalnya `fees` sekitar 1e-4 BTC), sehingga ekor panjang tidak terkompresi.

## Hasil utama

Rata-rata 10 seed pada data uji (time step 35-49).

| Model                | F1 illicit v1 | F1 illicit v2 | PR-AUC v1 | PR-AUC v2 |
| -------------------- | ------------- | ------------- | --------- | --------- |
| GraphSAGE Directed   | 0,499         | 0,549         | 0,399     | 0,529     |
| GraphSAGE Undirected | 0,529         | 0,575         | 0,457     | 0,598     |
| MLP saja             | 0,493         | 0,477         | 0,331     | 0,373     |

- Pada versi 2, rata-rata kedua GraphSAGE lebih tinggi daripada MLP pada kelima metrik. Setelah koreksi Bonferroni, selisih F1, PR-AUC, dan MCC signifikan untuk keduanya; Precision hanya untuk Undirected, Recall hanya untuk Directed.
- Pada versi 1, selisih F1 terhadap MLP tidak signifikan; yang signifikan hanya PR-AUC (keduanya) dan Recall Directed.
- Kesimpulan tentang manfaat message passing bergantung pada pra-pemrosesan, sehingga kedua versi dilaporkan.
- Penyebab GraphSAGE lebih diuntungkan oleh konversi satoshi belum diuji (masih dugaan).

### Visualisasi

![Perbandingan F1 dan PR-AUC, versi 1 vs versi 2](hasil_perbandingan/grafik_perbandingan_v1_v2.png)

*Rata-rata ± simpangan baku 10 seed pada time step uji 35-49. Konversi satoshi (v2) menaikkan F1 dan PR-AUC kedua GraphSAGE, sedangkan MLP tidak banyak berubah.*

![F1 illicit per time step uji, versi 1 vs versi 2](hasil_perbandingan/grafik_f1_per_step_v1_v2.png)

*F1 illicit per time step pada data uji. Semua model turun mendekati nol setelah time step 42 (concept drift; penyebabnya tidak dapat dibuktikan dari data ini).*

## Struktur repositori

```
.
├── main.ipynb                      # notebook utama (versi 1, versi 2, dan perbandingan)
├── requirements.txt
├── README.md
├── ellipticpp/                     # data mentah (tidak ikut repo, lihat bagian Data)
├── hasil/                          # hasil versi 1 (dibuat otomatis)
├── hasil_v2_all_btc/               # hasil versi 2 (dibuat otomatis)
└── hasil_perbandingan/             # perbandingan_v1_v2_bonferroni.csv, uji_antar_model.csv, tabel9_ringkasan_loss.csv, grafik
```

## Data

Unduh `txs_features.csv`, `txs_classes.csv`, dan `txs_edgelist.csv` dari
https://github.com/git-disl/EllipticPlusPlus lalu taruh di folder `ellipticpp/`.
Ukuran `txs_features.csv` sekitar 695 MB, sehingga data tidak disertakan di repositori ini.

## Instalasi

Proyek ini diuji menggunakan Python 3.10.

### 1. Membuat virtual environment

```bash
uv venv --python 3.10
```

### 2. Mengaktifkan virtual environment (opsional)

Windows:

```powershell
.venv\Scripts\activate
```

Linux:

```bash
source .venv/bin/activate
```

### 3. Menginstal dependency

```bash
uv pip install -r requirements.txt
```

### Dependency utama

- PyTorch
- PyTorch Geometric
- scikit-learn
- pandas
- NumPy
- Matplotlib
- SciPy

**Catatan:** Instalasi PyTorch dan PyTorch Geometric dapat memerlukan penyesuaian berdasarkan platform dan backend komputasi (CPU/CUDA). Ikuti petunjuk resmi masing-masing pustaka bila `requirements.txt` gagal dipasang.

## Menjalankan

Buka `main.ipynb`, lalu pilih **Restart**, kemudian **Run All**. Notebook dijalankan berurutan dari atas ke bawah.

## Isi `main.ipynb`

1. **Konfigurasi dan muat data:** 10 seed, rentang time step latih 1-27, validasi 28-34, uji 35-49, serta hyperparameter.
2. **Eksplorasi data:** fitur, kelas, struktur graf (density, derajat, edge lintas time step), pola edge antar kelas, dan proporsi illicit per time step.
3. **Pembagian temporal dan dasar metodologis:** pembagian data, serta tabel skewness fitur BTC pada data latih untuk dasar konversi satoshi.
4. **Model dan fungsi:** `GNNModel` (GraphSAGE), `MLPOnly`, fungsi pelatihan, pemilihan threshold, dan evaluasi.
5. **Versi 1:** pra-pemrosesan tanpa konversi satuan, eksperimen Directed, Undirected, dan MLP, ringkasan metrik, F1 per time step, dan kurva pelatihan.
6. **Versi 2:** langkah yang sama dengan konversi satoshi.
7. **Perbandingan:** uji Welch antarversi (dikoreksi Bonferroni), uji Welch antar-model per versi, ringkasan loss (Tabel 9), diagram batang, dan F1 per time step.

## Hasil tersimpan dan reproduksi

- Folder `hasil/` dan `hasil_v2_all_btc/` menyimpan metrik per seed, log epoch, dan probabilitas hasil pelatihan.
- Jika kedua folder sudah berisi hasil, notebook **memuat hasil tersimpan** tanpa melatih ulang.
- Jika folder kosong, notebook **melatih ulang** semua model (3 model x 10 seed x 2 versi). Prosesnya lama, dan angka bisa sedikit berbeda karena perbedaan perangkat dan versi pustaka.
- Pelatihan menggunakan GPU bila tersedia.
- `PATIENCE` sengaja dibuat lebih besar dari jumlah epoch (200) agar early stopping tidak aktif dan seluruh epoch terekam untuk analisis kurva. Bobot yang dipakai tetap bobot dengan F1 validasi terbaik.

## Keterbatasan

- F1 semua model turun mendekati nol setelah time step 42. Makalah Weber dkk. (2019) mengaitkannya dengan penutupan pasar gelap pada time step 43; hal ini tidak dapat dibuktikan dari data pada proyek ini.
- F1 validasi (sekitar 0,9) jauh di atas F1 uji (sekitar 0,5) pada semua model, dan ada tanda overfitting pada epoch akhir.
- Baseline GCN dan GAT serta graf alamat (wallet) belum diuji.
- `focal_loss` didefinisikan tetapi tidak dipakai pada eksperimen.

## Anggota Kelompok 8

- Fauzan Rafingudin (24031554111)
- Lintang Isa Mardani (24031554104)
- Rizqi Wahyu Gusniadi (24031554203)
- Gita Nurani (24031554122)

## Referensi

- Cheng, D. dkk. (2025). GNN for financial fraud detection: a review. Frontiers of Computer Science, 19(9). doi:10.1007/s11704-024-40474-y
- Zhou, J. dkk. (2020). Graph neural networks: a review of methods and applications. AI Open, 1. doi:10.1016/j.aiopen.2021.01.001
- Tong, G. & Shen, J. (2023). Financial transaction fraud detector based on imbalance learning and GNN. Applied Soft Computing, 149. doi:10.1016/j.asoc.2023.110984
- Van Belle, R. dkk. (2022). Inductive graph representation learning for fraud detection. Expert Systems with Applications. doi:10.1016/j.eswa.2021.116463
- Li, M., Jia, L., & Su, X. (2025). Global-local graph attention with cyclic pseudo-labels for Bitcoin AML. Scientific Reports. doi:10.1038/s41598-025-08365-9
- Elmougy, Y. & Liu, L. (2023). Demystifying fraudulent transactions and illicit nodes in the Bitcoin network. KDD 2023. doi:10.1145/3580305.3599803
- Weber, M. dkk. (2019). Anti-money laundering in Bitcoin: experimenting with GCNs for financial forensics. KDD Workshop on Anomaly Detection in Finance. arXiv:1908.02591
