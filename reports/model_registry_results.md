# Hasil Registry dan inferensi LK-07

## Perbandingan versi

| Versi | Parameter (trees / depth / leaf) | Bikes RMSE | Docks RMSE | Mean RMSE | Keputusan |
| --- | --- | ---: | ---: | ---: | --- |
| 1 | 200 / 16 / 2 | 3.784177 | 3.677250 | 3.730714 | Baseline awal |
| 2 | 200 / 16 / 2 | 3.449076 | 3.302842 | 3.375959 | Pembanding |
| 3 | 200 / 16 / 2 | 3.449076 | 3.302842 | 3.375959 | Dipilih, Production |
| 4 | 250 / 16 / 2 | 3.456059 | 3.307279 | 3.381669 | Kandidat parameter baru |

Mean RMSE lebih rendah lebih baik. Versi 1 sampai 4 diuji pada feature table
yang sama dengan split kronologis, 7.452 baris training dan 2.484 baris
validasi. Mean RMSE v3 turun 0.354755 atau sekitar 9.5 persen dibandingkan
baseline v1. RMSE bikes turun 0.335101 dan RMSE docks turun 0.374408.

V2 dan v3 memiliki parameter yang sama, yaitu 200 trees, max_depth 16, dan
min_samples_leaf 2. Keduanya sama pada enam desimal. Pada nilai penuh, mean
RMSE v2 hanya lebih rendah 0.0000000000000004, selisih yang tidak bermakna
secara praktis. V3 dipertahankan karena merupakan versi LK-06 yang ditetapkan
sebagai kandidat rilis dan dipilih untuk promosi. V2 tetap dicatat sebagai
pembanding dengan performa setara.

V4 mengubah n_estimators dari 200 menjadi 250 dengan parameter lain dan data
evaluasi tetap sama. RMSE bikes naik 0.006983, RMSE docks naik 0.004437, dan
mean RMSE naik 0.005710 atau sekitar 0.17 persen dibandingkan v3. Karena
galatnya lebih tinggi pada kedua target, v4 tidak menggantikan v3 untuk
inferensi.

## Transisi dan lineage

- Registered model: `GBFSBikeAvailabilityRegressor`
- Production version: `3`
- Run ID: `7a1a6c9ab27a44378c36b69a6072f9e3`
- Transisi: `None -> Staging -> Production`
- URI: `models:/GBFSBikeAvailabilityRegressor/Production`
- Pointer DVC metadata: `models/production_model.yaml.dvc`
- Metadata model: `models/production_model.yaml` (tersimpan di cache DVC lokal)
- Dataset feature table dilatih dari snapshot sampai 22 Oktober 2026.

Metadata mencatat hash SHA-256 feature table, pointer DVC processed dan raw,
parameter, metrik, run ID, dan source URI model. Untuk membangun ulang YAML pada
lokal, jalankan `dvc pull` bila object tersedia di remote DVC.

## Uji inferensi

Perintah `python src/modeling/infer_registry.py` berhasil memuat model melalui
URI Production, memvalidasi input 14 fitur, dan menghasilkan prediksi berikut
untuk satu baris stasiun:

| Target | Prediksi |
| --- | ---: |
| Jumlah sepeda tersedia +30 menit | 1.714575 |
| Jumlah dock kosong +30 menit | 15.240376 |

Perintah ini memakai satu baris terakhir dari `data/processed/station_features.csv`
sebagai input demonstrasi. Layanan inferensi nantinya perlu memberi satu
observasi stasiun baru dengan skema fitur yang sama.

## Batasan interpretasi

Promosi stage tidak melatih ulang model dan tidak memperbarui data yang dipakai.
Untuk memakai data GBFS yang lebih baru, jalankan ingestion, preprocessing,
perbarui pointer DVC, latih dan evaluasi kandidat baru, lalu promosikan model
baru setelah perbandingan metrik. Bukti UI daftar versi tersedia di MLflow
lokal. Hasil stage diverifikasi setelah transisi melalui API Registry.
