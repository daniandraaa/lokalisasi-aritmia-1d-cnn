# PVC Origin: aplikasi lokalisasi ECG untuk studi AGERS

Prototipe yang menjalankan **bobot CNN-only V14 asli** untuk prediksi tingkat rekaman LVOT versus RVOT. ECG 12 sadapan dikirim melalui HTTP dari browser replay, klien gateway terpisah, atau unggahan CSV. Random Forest asli tersedia sebagai pembanding. Tidak ada training ulang atau perubahan artefak penelitian.

## Menjalankan

Dari root proyek `TA GUWEH`:

```sh
.venv/bin/python -m iot_localization
```

Buka `http://127.0.0.1:8765`. Pilih rekaman dataset, kecepatan pengiriman, lalu **Proses rekaman**. Katalog menampilkan seluruh **334 rekaman** yang tersedia di `PVCVTRawECGData`: 230 development, 59 hold-out historis, 5 Summit, dan 40 tanpa label lokasi. Pengelompokan dataset dipertahankan; alias development ECG-001 sampai ECG-230 tetap sama, lalu hold-out ditambahkan sebagai ECG-231 sampai ECG-289. Sebanyak 289 rekaman termasuk kohort LVOT/RVOT dan dapat diproses. Summit dan data tanpa label tetap terlihat dalam katalog dengan alasan pengecualian, tetapi tidak dipaksakan menjadi kasus LVOT/RVOT. Rekaman dibaca langsung dari CSV mentah, lalu menjalani preprocessing dan inferensi. Hasil pada rekaman development bukan evaluasi akurasi pasien baru.

Default: ensemble **lima CNN** seed 42–46 dan lima Random Forest, sesuai agregasi ensemble pada laporan offline. Untuk menguji satu model:

```sh
.venv/bin/python -m iot_localization --seeds 42 --port 8766
```

Fingerprint, jumlah model, waktu inferensi, dan seed pada ekspor mengikuti konfigurasi yang benar-benar dijalankan. Angka ensemble tidak boleh dilaporkan sebagai hasil satu CNN.

## Gateway terpisah

Jalankan server, lalu kirim rekaman mentah dari terminal kedua:

```sh
.venv/bin/python -m iot_localization.gateway PATH_KE_ECG.csv --speed 1 --label REPLAY-001
```

`--speed 1` mengikuti waktu akuisisi 2000 sampel/detik; `--speed 5` dipercepat lima kali; `--speed 0` tanpa jeda. Kecepatan replay bukan hasil pengukuran latensi perangkat fisik. Gateway menggunakan sampel aktual dan protokol HTTP yang sama dengan perangkat eksternal; tidak mengambil prediksi dari tabel hasil lama.

CSV harus mempunyai **tepat 12 header** `I,II,III,aVR,aVL,aVF,V1,V2,V3,V4,V5,V6` (urutan bebas), nilai numerik finite, panjang 5000–240000 sampel, sampling 2000 Hz, serta amplitudo mentah dalam skala asli dataset. Kolom indeks/waktu harus dihapus. Server tidak menebak satuan amplitudo, tidak meresampling, dan tidak menerima sinyal satu sadapan.

Untuk LAN, tetapkan sendiri `PVC_IOT_API_TOKEN` pada environment server dan gateway, lalu jalankan server dengan `--host 0.0.0.0`. Isi token yang sama pada bagian **Kunci koneksi LAN** di dashboard. Gunakan alamat LAN komputer server pada `--url`. Jangan mengekspos server riset ini langsung ke internet; deployment internet memerlukan HTTPS dan pengelolaan akses/operasional tersendiri.

## API akuisisi

Semua waktu ISO pada API disimpan dalam UTC. Pengurutan menggunakan `sequence` dan `offset` dalam satuan sampel. Ketika token diaktifkan, tambahkan `Authorization: Bearer <token>`; jangan simpan token dalam kode atau hasil penelitian.

1. `GET /api/status`: status dan identitas model, kelas, fs, window, seed, serta fingerprint.
   `GET /api/recordings`: katalog rekaman dataset; `GET /api/recordings/ECG-001`: data ECG dari CSV proyek dalam urutan 12 sadapan yang dinyatakan API.
2. `POST /api/sessions`: buat sesi dari JSON berikut.

```json
{
  "label": "REPLAY-001",
  "source": "http_gateway",
  "sample_rate": 2000,
  "leads": ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"],
  "signal_unit": "dataset_native",
  "expected_samples": 60000,
  "compare_rf": true
}
```

3. `POST /api/sessions/{id}/chunks`: `{"sequence": 0, "offset": 0, "samples": [[...12 nilai...], ...]}`. Maksimal 8000 sampel/chunk. Chunk berikutnya menaikkan sequence satu dan offset sesuai jumlah sampel yang benar-benar diterima. Kiriman ulang dengan sequence, offset, dan data identik bersifat idempoten; isi berbeda atau urutan melompat ditolak dengan HTTP 409.
4. `GET /api/sessions/{id}`: status, jumlah sampel diterima, envelope waveform, dan hasil jika tersedia.
5. `POST /api/sessions/{id}/finish` dengan `{}`: finalisasi setelah semua sampel lengkap. Memanggil finish lagi pada sesi selesai mengembalikan hasil yang sama tanpa inferensi ulang.
6. `POST /api/sessions/{id}/cancel` dengan `{}`: hentikan akuisisi yang masih menerima data.
7. `GET /api/export.csv`: unduh ringkasan sesi tersimpan.

`POST /api/upload` menerima body CSV UTF-8 untuk pemrosesan satu rekaman. `POST /api/sessions/{id}/observations` menerima empat waktu klien: `client_end_to_end_ms`, `finish_roundtrip_ms`, `chunk_rtt_p50_ms`, `chunk_rtt_p95_ms`. Gateway/browser mengukurnya dengan jam monotonic pada klien. Untuk upload, tiga metrik gateway yang tidak tersedia diisi null, bukan nol.

Sesi dibatasi 120 detik, maksimal 12 sesi dalam memori; sesi lama kedaluwarsa setelah 30 menit saat sesi baru dibuat. Hasil selesai dan manifest model disimpan ke `output/iot_localization/sessions/`. Gelombang mentah tidak disimpan aplikasi; preview tetap di memori selama sesi masih tersedia. Riwayat dashboard menampilkan proses server saat ini; ekspor CSV juga membaca hasil proses sebelumnya.

## Perbandingan CNN dengan Random Forest

Bagian **CNN vs Random Forest** memuat akurasi, macro-F1, ROC-AUC, balanced accuracy, macro-precision, macro-recall, sensitivitas LVOT/RVOT, confusion matrix, dan ukuran checkpoint. Tidak ada angka ilustrasi atau hasil satu rekaman yang disebut sebagai akurasi seluruh dataset.

Tampilan default adalah **CV development 230 pasien**, dengan **macro-F1** sebagai angka utama: CNN 0,9034 dan Random Forest 0,7753. Akurasi ditampilkan terpisah. Hasil hold-out historis tetap tersedia melalui pemilih sumber evaluasi; pergantian tampilan tidak mengubah bobot atau hasil eksperimen.

- **Hold-out historis:** 59 pasien dengan prediksi tersimpan yang identik antar-model. Agregasi seed mengikuti konfigurasi server yang sedang aktif. Default lima seed: akurasi CNN 0,864407 dan RF 0,813559; macro-F1 CNN 0,828488 dan RF 0,720860. Perbandingan dihitung ulang dari tabel probabilitas tersimpan, tanpa training, pemilihan konfigurasi, atau pengukuran hold-out baru.
- **CV development:** 230 pasien; 5 fold × 3 seed pada konfigurasi CNN G04 yang telah dipilih, dibanding RF standar. Nilai tabel adalah rerata ± SD dari 15 fit. Confusion matrix CV menjumlahkan 690 observasi OOF (230 pasien × 3 seed), yang secara eksplisit tidak disebut 690 pasien. Ini bukan nested CV.
- RF pada eksperimen ini memakai konfigurasi standar tanpa tuning. Perbedaan tuning tetap dinyatakan di antarmuka; angka tidak membuktikan semua konfigurasi CNN selalu mengungguli semua RF.

Tombol **Ukur efisiensi** menjalankan kedua pipeline pada rekaman terpilih: satu warm-up kemudian 5, 10, atau 20 pengulangan terukur. Tabel memisahkan preprocessing CNN, inferensi CNN, ekstraksi fitur RF, inferensi RF, dan total masing-masing pipeline. Setiap tahap memuat rerata, median/P50, dan P95. Rasio kecepatan memakai median total pipeline RF dibagi CNN pada rekaman, mesin, dan seed yang sama. Rasio ini berlaku untuk rekaman tersebut, bukan rata-rata seluruh 289 pasien.

Waktu benchmark tidak mencakup pembacaan CSV, akuisisi, serialisasi, jaringan, atau render. Waktu gateway tetap terpisah di metrik sesi. Checkpoint size adalah ukuran file, bukan RAM runtime. Jumlah parameter CNN tidak disamakan dengan jumlah pohon RF.

API tambahan:

- `GET /api/benchmark`: hasil evaluasi tersimpan, cakupan pasien, dan hash sumber.
- `POST /api/benchmark/efficiency` dengan `{"recording_id":"ECG-001","repeats":10}`: pengukuran aktual; 3–20 pengulangan didukung API, satu warm-up.
- `GET /api/benchmark/efficiency`: pengukuran terakhir pada proses server ini.
- `GET /api/benchmark/export.json`: ekspor evaluasi dan pengukuran terakhir, termasuk waktu setiap pengulangan dan identitas model. Bukti pengukuran juga tersimpan pada subfolder `sessions/benchmarks/`.

## Konsistensi dengan eksperimen

- CNN: `results/research_v14/20261018_audit_cnn_v14/ablfinal/cnn_only/seed_*/model.pth`, arsitektur `research_v14_ablation.models`, 170914 parameter/model, G04 (augmentasi GAN hanya saat training).
- Scaler: `scalers/final/scaler.joblib` dari run CNN yang sama; checksum diverifikasi terhadap provenance.
- Preprocessing: fungsi `research_v2.data.denoise` dan parameter dari manifest cache 2000 Hz. High-pass 0,5 Hz orde 4, `sosfiltfilt`, DWT coif5 level 5, SURE soft threshold.
- Window lengkap: 5000 sampel, overlap 50%. Bagian ekor yang tidak membentuk window lengkap diabaikan CNN, sama seperti offline.
- Agregasi: rata-rata probabilitas window per pasien/rekaman, kemudian rata-rata antar-seed. Threshold RVOT > 0,5.
- RF: model `20261015_non_cnn_baselines_v14/final/random_forest/seed_*/model.joblib`, 132 fitur morfologi/RR dari rekaman mentah lengkap, ekstraktor V11, kelas 0=LVOT dan 1=RVOT. Biaya ekstraksi fitur dicatat terpisah.

**Preprocessing nonkausal memerlukan seluruh rekaman.** Dashboard menampilkan data yang sedang diterima, tetapi prediksi final menunggu akuisisi selesai. Filter per chunk akan mengubah input model dan tidak identik dengan eksperimen. Prediksi window sementara, filter kausal, dan lokalisasi kontinu memerlukan eksperimen validasi tambahan.

## Pengujian

```sh
.venv/bin/python -m unittest iot_localization.tests.test_application -v
```

Pengujian membaca dua rekaman hold-out historis (ID pertama masing-masing kelas sebenarnya, tidak dipilih berdasarkan prediksi) dan membandingkan probabilitas hasil pemrosesan CSV mentah dengan tabel prediksi offline tiap seed yang sudah dibekukan. Tidak ada pemilihan model, tuning, atau klaim hold-out baru dari pengujian ini. Pengujian lain mengirim data melalui HTTP aktual, memeriksa kiriman ulang/out-of-order, finalisasi parsial, urutan sadapan, input invalid, token, proteksi origin, dan ekspor hasil. Hasil test adalah pemeriksaan implementasi, bukan estimasi akurasi klinis tambahan.

## Pengukuran untuk paper

Ekspor memisahkan preprocessing, inferensi CNN, fitur RF, inferensi RF, waktu pengolahan server, elapsed akuisisi, dan elapsed sesi. `client_end_to_end_ms` adalah waktu sejak proses dimulai pada gateway/browser sampai respons final diterima (sebelum render visual selesai). Untuk pengiriman dari browser, waktu ini juga mencakup pengambilan rekaman dataset dari server. `finish_roundtrip_ms` adalah RTT request finish, termasuk pengolahan server; bukan latensi jaringan murni. Chunk RTT mencakup serialisasi/pengiriman, penerimaan dan validasi server, serta respons HTTP.

Bandingkan performa satu CNN dengan satu RF atau ensemble dengan ensemble pada perangkat dan jumlah pengulangan yang sama. Benchmark CNN-only tanpa RF dapat memakai gateway `--cnn-only`. Nyatakan apakah preprocessing, akuisisi, dan transfer termasuk dalam tiap angka. Warm-up dan pengulangan dibutuhkan sebelum melaporkan p50/p95 benchmark; satu sesi demo bukan benchmark final.

## Batas klaim naskah

Yang sudah diimplementasikan: **HTTP-connected replay prototype for record-level LVOT/RVOT origin prediction**, dashboard waveform, inferensi bobot asli, RF, dan pencatatan latensi terpisah. Belum diimplementasikan: akuisisi dari sensor ECG fisik, MQTT, validasi perangkat baru, deteksi kejadian PVC, atau deployment klinis. Probabilitas yang ditampilkan belum dikalibrasi. Ini mempertahankan batas kontribusi aplikasi AGERS dan eksperimen metode Q1.
