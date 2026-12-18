# Lokalisasi Aritmia Saluran Keluar Ventrikel

Menggunakan *ensemble* 1D CNN ringkas dengan *gateway* IoT berbasis web.

Tugas Akhir S1 Informatika, Telkom University, 2026.
Daniandra Prayudisty Ilham, dibimbing oleh Assoc. Prof. Satria Mandala, S.T., M.Sc., Ph.D.

![Poster Tugas Akhir](docs/poster.png)

## Ringkasan

Dari EKG 12 sadapan, sistem memperkirakan apakah aritmia ventrikel (PVC/VT) berasal dari saluran keluar ventrikel kanan (RVOT) atau kiri (LVOT). Perkiraan ini membantu dokter merencanakan akses sebelum ablasi.

1. **EKG 12 sadapan.** Sinyal disaring (Butterworth 0,5 Hz dan wavelet coif5), lalu dibagi menjadi jendela 2,5 detik dengan langkah 1,25 detik.
2. **Ensemble 1D CNN.** Lima CNN (seed 42–46, masing-masing 170.914 parameter) menilai semua jendela. Probabilitas dirata-ratakan per rekaman, lalu antarmodel.
3. **Aplikasi web PVC Origin.** Gateway HTTP menerima EKG secara bertahap per *chunk*, memeriksa kelengkapan, lalu menjalankan pipeline yang sama dengan evaluasi offline.

## Hasil utama

Data: basis data EKG 12 sadapan Ningbo (Zheng dkk., 2020), kohort 289 pasien (71 LVOT, 218 RVOT).

| Evaluasi | 1D CNN | Random Forest | XGBoost |
|---|---|---|---|
| AUC, data uji 59 pasien | **0,941** | 0,741 | 0,798 |
| Macro-F1, data uji 59 pasien | **0,828** | 0,721 | 0,721 |
| LVOT benar, data uji | **12/14** | 7/14 | 7/14 |
| AUC, validasi silang 230 pasien | **0,904** | 0,851 | 0,859 |

- Selisih AUC pada data uji didukung interval bootstrap. Selisih macro-F1 dan selisih pada validasi silang **belum signifikan**.
- Gateway menghasilkan keputusan yang sama dengan proses offline pada **59/59** rekaman uji.
- Mengubah ukuran *batch* inferensi dari 16 ke 8 jendela menurunkan waktu proses P95 (4 thread CPU) dari 2.745,1 ms menjadi 109,6 ms.
- Probabilitas CNN belum dikalibrasi. Langkah berikutnya: validasi di rumah sakit lain dan uji dengan perekam EKG fisik.

## Isi repositori

| Folder | Isi |
|---|---|
| `iot_localization/` | Server HTTP, gateway, dan dasbor web PVC Origin, beserta tesnya |
| `research_agers2026/` | Pipeline penelitian final: protokol, pelatihan, GAN, audit, benchmark latensi |
| `src/`, `research_v2` … `research_v14_ablation/` | Modul pendukung (data, preprocessing, model, pelatihan) yang dipakai pipeline final |
| `docs/poster.png` | Poster Tugas Akhir |

Repositori ini **tidak** berisi data pasien, hasil eksperimen, atau bobot model.

## Menjalankan

1. Gunakan Python 3.14 (versi yang dipakai penelitian) dan pasang dependensi:

   ```sh
   python -m venv .venv
   .venv/bin/pip install -r requirements.txt
   ```

2. Unduh basis data Ningbo dari [figshare](https://doi.org/10.6084/m9.figshare.c.4668086.v2) lalu letakkan `Diagnosis.xlsx` di root repositori dan rekaman CSV mentah di `PVCVTRawECGData/`.
3. Latih dan evaluasi model dengan pipeline di `research_agers2026/` (lihat `protocol.yaml`).
4. Jalankan aplikasi web, lalu buka `http://127.0.0.1:8765`:

   ```sh
   .venv/bin/python -m iot_localization
   ```

Petunjuk API gateway ada di [`iot_localization/README.md`](iot_localization/README.md).

## Sumber data

J. Zheng, G. Fu, K. Anderson, H. Chu, and C. Rakovski, "A 12-lead ECG database to identify origins of idiopathic ventricular arrhythmia containing 334 patients," *Scientific Data*, vol. 7, 98, 2020. doi:10.1038/s41597-020-0440-8

## Publikasi

D. P. Ilham and S. Mandala, "Outflow-Tract Arrhythmia Localization Using a Compact 1D CNN Ensemble with a Web-Based IoT Gateway," dipresentasikan di 2026 IEEE AGERS, Jakarta, Desember 2026.

---

*English summary.* This repository contains the final code for an undergraduate thesis on localizing outflow-tract ventricular arrhythmias (LVOT vs. RVOT) from 12-lead ECGs with a compact 1D CNN ensemble, served through a web-based IoT gateway. Data, trained weights, and experiment outputs are not included.

## Lisensi

Kode dirilis dengan [lisensi MIT](LICENSE). Basis data Ningbo tunduk pada lisensinya sendiri dan tidak disertakan di repositori ini.
