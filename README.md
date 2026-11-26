# MLOps GBFS Bike-Sharing Forecasting

Repositori ini merupakan fondasi teknis proyek MLOps untuk memprediksi ketersediaan sepeda dan slot dok pada sistem bike-sharing menggunakan data General Bikeshare Feed Specification (GBFS).

## Latar Belakang

Sistem bike-sharing menghadapi ketidakseimbangan distribusi sepeda antarstasiun. Pada waktu tertentu, sebuah stasiun dapat kehabisan sepeda, sedangkan stasiun lain dapat penuh sehingga tidak memiliki slot kosong untuk pengembalian.

Informasi prediktif diperlukan agar operator dapat melakukan rebalancing sebelum kegagalan layanan terjadi. Proyek ini dirancang untuk mengembangkan sistem yang memprediksi kondisi stasiun dalam waktu 30 menit ke depan serta dapat diperbarui ketika pola data berubah.

## Tujuan Proyek

Proyek ini bertujuan untuk:

1. Mengumpulkan data ketersediaan stasiun secara berkala dari GBFS.
2. Memprediksi jumlah sepeda tersedia dan slot dok kosong 30 menit ke depan.
3. Mengidentifikasi stasiun yang berpotensi kosong atau penuh.
4. Mengevaluasi model menggunakan skema validasi deret waktu.
5. Menyiapkan mekanisme monitoring dan continuous training pada tahap berikutnya.
6. Menjaga proses pengembangan tetap reproducible melalui GitHub Codespaces.

## Machine Learning Task

Task utama proyek adalah time-series forecasting pada level stasiun.

| Komponen           | Deskripsi                                                                            |
| ------------------ | ------------------------------------------------------------------------------------ |
| Input              | Riwayat ketersediaan sepeda, slot dok, waktu, kapasitas stasiun, dan fitur pendukung |
| Target utama       | Jumlah sepeda dan slot dok yang tersedia                                             |
| Forecast horizon   | 30 menit ke depan                                                                    |
| Unit prediksi      | Setiap stasiun bike-sharing                                                          |
| Metrik teknis      | MAE dan RMSE                                                                         |
| Output operasional | Kondisi kosong, normal, atau penuh                                                   |

Pada tahap selanjutnya, hasil regresi dapat diterjemahkan menjadi kelas operasional untuk membantu menentukan prioritas rebalancing.

## Sumber Data

Data utama direncanakan berasal dari feed real-time Citi Bike yang menggunakan standar GBFS.

Discovery endpoint:

```text
https://gbfs.citibikenyc.com/gbfs/2.3/gbfs.json
```

Feed utama yang digunakan adalah:

| Feed                  | Kegunaan                                                    |
| --------------------- | ----------------------------------------------------------- |
| `station_information` | Identitas, nama, koordinat, dan kapasitas stasiun           |
| `station_status`      | Jumlah sepeda tersedia, slot kosong, dan status operasional |
| Trip history          | Informasi perjalanan historis sebagai data pendukung        |

Capture operasional yang terus bertambah tidak disimpan langsung dalam Git. Snapshot JSON dan hasil preprocessing dikelola dengan DVC; Git menyimpan file pointer DVC, sedangkan isi dataset berada di cache DVC. Untuk berbagi data lintas mesin, konfigurasi DVC remote diperlukan.

## Data ingestion dan preprocessing GBFS

Skrip LK-04 mengambil feed `station_information` dan `station_status` melalui discovery endpoint Citi Bike GBFS. Jalankan perintah dari direktori utama repository. Dependency `requests` dan `pandas` sudah tercantum di `requirements.txt`.

### Mengambil satu snapshot

```bash
python src/ingest_data.py
```

Secara default, skrip mencoba setiap request maksimal tiga kali, memakai timeout 20 detik, lalu menyimpan pasangan file JSON dengan timestamp UTC sampai mikrodetik. Snapshot lama tidak ditimpa. Manifest per snapshot mencatat URL, status HTTP, versi feed, jumlah stasiun, ukuran file, dan SHA-256 di `reports/evidence/`.

`src/ingest_data.py` adalah skrip utama. `src/data/ingest_gbfs.py` hanya jalur lama yang meneruskan perintah ke skrip utama; gunakan `ingest_data.py` untuk pekerjaan baru.

### Menjalankan polling setiap lima menit

```bash
python src/ingest_data.py --watch --interval-seconds 300
```

Polling berjalan sampai dihentikan dengan `Ctrl+C`. Jika satu siklus gagal setelah retry, skrip mencatat error dan tetap mencoba pada siklus berikutnya. Untuk penjadwalan yang dikelola di luar proses terminal, jalankan perintah satu kali dari scheduler dengan interval lima menit.

Discovery URL, direktori output, timeout, jumlah retry, dan interval dapat diubah melalui argumen CLI. Contoh:

```bash
python src/ingest_data.py \
  --discovery-url https://gbfs.citibikenyc.com/gbfs/2.3/gbfs.json \
  --raw-dir data/raw \
  --evidence-dir reports/evidence \
  --timeout 20 \
  --retries 3
```

### Membersihkan dan menggabungkan data

```bash
python src/preprocess.py
```

Preprocessing mencari pasangan JSON berdasarkan timestamp, mempertahankan file mentah, lalu:

* membuang duplikat `station_id` di dalam satu feed dengan mempertahankan record terakhir;
* menggabungkan feed berdasarkan `station_id` dan mencatat ID yang tidak memiliki pasangan;
* menolak kapasitas kosong/non-numerik/tidak positif/non-bulat serta hitungan sepeda atau dok yang kosong/non-numerik/negatif/non-bulat;
* mengubah `last_reported` menjadi UTC dan menormalkan flag operasional menjadi 0/1;
* mempertahankan nilai yang hilang sebagai kosong, bukan mengubahnya menjadi nol.

Hasil per snapshot dan catatan penolakan disimpan di `data/interim/`. Tabel gabungan fitur disimpan di `data/processed/station_features.csv`; isinya mencakup rasio ketersediaan, fitur waktu UTC, nilai snapshot sebelumnya, dan target observasi sekitar 30 menit ke depan jika snapshot masa depan tersedia dalam toleransi 150 detik. Baris tanpa target tetap tersimpan dengan nilai target kosong. Manifest preprocessing ada di `data/interim/preprocess_manifest.json`.

Direktori hasil yang terus bertambah diabaikan oleh Git. Snapshot JSON contoh di `data/raw/` dikelola oleh DVC agar preprocessing dapat dijalankan ulang tanpa menunggu polling baru. Untuk memulihkan data pada clone baru, proyek memerlukan DVC remote dan `dvc pull`.

### Versioning dataset dengan DVC

DVC melacak snapshot mentah pada `data/raw/` dan tabel fitur pada `data/processed/`. File `data/raw.dvc` dan `data/processed.dvc` menyimpan hash serta metadata direktori; file data tidak disimpan sebagai blob Git. Aturan dalam `data/.gitignore` menjaga isi direktori data tetap di luar Git. Setelah instalasi DVC dan `dvc init`, alur versi awal adalah:

```bash
dvc add data/raw data/processed
git add data/raw.dvc data/processed.dvc data/.gitignore
git commit -m "Track initial GBFS data with DVC"
```

Setelah mengambil snapshot baru, jalankan preprocessing dan perbarui pointer DVC. `dvc unprotect` membuat hasil preprocessing yang dilindungi cache aman untuk ditulis ulang.

```bash
python src/ingest_data.py
dvc unprotect data/processed
python src/preprocess.py
dvc add data/raw data/processed
git add data/raw.dvc data/processed.dvc
git add reports/evidence/gbfs_capture_*.json
git commit -m "Add new GBFS data version"
```

Periksa apakah workspace sesuai metadata DVC, lalu bandingkan dua revisi Git yang menyimpan pointer tersebut:

```bash
dvc status
dvc diff <commit-awal> <commit-baru> --show-hash
```

`dvc diff` merangkum file yang ditambahkan atau berubah beserta hash-nya; perintah ini tidak membandingkan isi CSV per baris. Untuk memeriksa pertambahan baris tabel, gunakan `wc -l data/processed/station_features.csv` dan kurangi satu untuk header.

Pada simulasi proyek ini, commit baseline `359df27` dibandingkan dengan versi baru `4b1f91f`: dua snapshot JSON bertambah, direktori `data/raw/` berubah, dan `data/processed/station_features.csv` berubah dari 4.948 menjadi 7.431 baris termasuk header. Simpan file `.dvc` dan `data/.gitignore` di Git agar versi metadata dapat dibandingkan. `git push` mengirim kode dan metadata Git; `dvc push` mengirim object dataset ke DVC remote.

### Menyimpan object DVC ke MinIO lokal

`docker-compose.yaml` menjalankan image MinIO dari Chainguard dengan digest tetap dan named volume agar object tetap tersimpan setelah container dihentikan. Port API dan Console hanya dibuka di komputer lokal. Remote `minio` sudah ditetapkan di `.dvc/config` sebagai endpoint S3-compatible `http://localhost:9000` dengan bucket `dvc-data`.

Tambahkan `MINIO_ROOT_USER` dan `MINIO_ROOT_PASSWORD` dari `.env.example` ke `.env` lokal. Jangan commit `.env`. Setelah Docker Desktop/daemon berjalan, mulai MinIO:

```bash
docker compose up -d minio
```

Buka `http://localhost:9001`, masuk menggunakan kredensial dari `.env`, lalu buat bucket bernama `dvc-data`. Setelah bucket dibuat, muat variabel dari `.env` ke shell dan simpan kredensial DVC di konfigurasi lokal yang diabaikan Git:

```bash
set -a
source .env
set +a
dvc remote modify --local minio access_key_id "$MINIO_ROOT_USER"
dvc remote modify --local minio secret_access_key "$MINIO_ROOT_PASSWORD"
```

Kirim object yang dirujuk metadata DVC saat ini ke MinIO:

```bash
dvc push
```

Pada clone lain, siapkan MinIO dengan bucket dan kredensial yang sama, lalu jalankan `dvc pull`. `docker compose down` menghentikan service tanpa menghapus named volume; `docker compose down -v` menghapus volume dan seluruh object yang tersimpan di MinIO.

Dataset yang dirujuk `data/processed.dvc` sudah dikirim ke MinIO lokal dan diuji dengan pengambilan ulang menggunakan cache terpisah. Object DVC lainnya perlu dikirim secara terpisah jika dibutuhkan.

## Training dan tracking eksperimen dengan MLflow

MLflow dipasang di virtual environment lokal melalui `requirements.txt`. Skrip
`src/modeling/train.py` menjalankan tiga konfigurasi `RandomForestRegressor`
dengan split kronologis, lalu mencatat parameter, MAE/RMSE/R², model, dan hash
dataset serta kode ke experiment `GBFS Bike Availability Forecasting`.

Aktifkan environment dan jalankan training dari root repository:

```bash
source .venv/bin/activate
python src/modeling/train.py
```

Training sekarang menghasilkan metadata kandidat di `tmp/mlops/candidate.json`
dan ringkasan di `tmp/mlops/training-results.md`. Kandidat belum didaftarkan ke
Registry. Gunakan `MLFLOW_TRACKING_URI` untuk menghubungkan training ke server
MLflow, misalnya `http://127.0.0.1:5000` pada self-hosted runner di komputer yang
sama. Jika variabel tersebut tidak ditetapkan, training memakai `mlflow.db` lokal.

Sebelum training otomatis, workflow mengambil `data/processed.dvc` dan menjalankan
`python -m src.modeling.validate_dataset`. Validasi memeriksa skema, nilai, waktu,
serta pemisahan kronologis. Observasi training yang label masa depannya belum
tersedia saat awal validasi dikeluarkan dari training. Bila tidak ada baris
training yang tersisa, proses berhenti dan memerlukan data berlabel dari waktu
lain. Nilai jumlah yang melebihi kapasitas dicatat sebagai peringatan agar dapat
ditinjau tanpa mengubah dataset secara otomatis.

Dataset DVC terbaru memiliki data validasi dari 9 November 2026, setelah label
training pada Oktober tersedia. Angka evaluasi LK-06 dan LK-07 berasal dari split
sebelumnya, ketika label training masih bertumpang tindih dengan awal waktu
validasi. Perbandingan historisnya perlu dievaluasi ulang dengan pemisahan waktu
yang sesuai.

Untuk membuka dashboard lokal, jalankan di terminal lain:

```bash
mlflow server --backend-store-uri sqlite:///mlflow.db --host 127.0.0.1 --port 5000
```

Buka `http://127.0.0.1:5000` dan pilih experiment tersebut untuk membandingkan
run. Database SQLite dan model artifacts MLflow tetap di komputer lokal dan
diabaikan oleh Git. Laporan hasil beserta parameter model dengan mean RMSE
terendah ada di `reports/mlflow_experiment_report.md`.

## Registry, promosi, dan inferensi model (LK-07)

Model terdaftar menggunakan nama `GBFSBikeAvailabilityRegressor`. Versi 1--3
berasal dari eksperimen LK-06. Kandidat versi 4 dilatih dengan parameter
berbeda (`n_estimators=250`, `max_depth=16`, `min_samples_leaf=2`) melalui:

```bash
source .venv/bin/activate
python src/modeling/register_candidate.py
```

Bandingkan metrik `mean_rmse` di MLflow; makin rendah makin baik. Pada data
validasi dan split kronologis yang sama, v3 memperoleh mean RMSE 3.375959,
sedangkan kandidat v4 memperoleh 3.381669. Karena v3 lebih baik, v3 dipilih
untuk inferensi. Jalankan transisi `None -> Staging -> Production` dan tulis
metadata lineage ke `models/production_model.yaml` dengan:

```bash
python src/modeling/promote_model.py 3
dvc add models/production_model.yaml
git add models/production_model.yaml.dvc models/.gitignore
```

`models/production_model.yaml.dvc` adalah pointer DVC untuk metadata versi
Production. File YAML yang dirujuk mencatat nama dan versi Registry, run ID,
parameter, metrik, hash feature table, serta hash pointer DVC data mentah dan
data terproses. Simpan file pointer tersebut di Git agar lineage dapat ditinjau
dan dibandingkan antar commit.

Uji kesiapan inferensi dengan model stage Production:

```bash
python src/modeling/infer_registry.py
```

URI default adalah `models:/GBFSBikeAvailabilityRegressor/Production`. Model
memprediksi jumlah sepeda dan dock kosong untuk input stasiun baru berbentuk
DataFrame dengan 14 fitur yang sama seperti signature saat training. Untuk
menggunakan nama model atau endpoint MLflow lain, lihat opsi `--help` pada kedua
skrip.

Laporan bukti LK-07 disimpan di `reports/model_registry_report.pdf`; sumber
angka dan metadata dapat diperiksa di `reports/model_registry_results.md`.
MLflow stages dipakai karena merupakan persyaratan LK-07; dokumentasi MLflow
menandai stages deprecated dan merekomendasikan aliases untuk implementasi
baru.

## Rencana Pipeline MLOps

```mermaid
flowchart TD
    A["GBFS Data Source"] --> B["Data Ingestion"]
    B --> C["Data Validation"]
    C --> D["Data Storage"]
    D --> E["Feature Engineering"]
    E --> F["Model Training"]
    F --> G["Model Evaluation"]
    G --> H["Model Registry"]
    H --> I["Inference"]
    I --> J["Monitoring"]
    J --> K["Retraining Trigger"]
    K --> F
```

Pipeline tersebut merupakan rancangan pengembangan jangka panjang. Implementasi pada tahap saat ini berfokus pada standardisasi repository dan lingkungan pengembangan.

## Struktur Repository

```text
MLOps-GBFS-Bike-Sharing/
├── .devcontainer/
│   └── devcontainer.json
├── config/
├── data/
│   ├── external/
│   ├── interim/
│   ├── processed/
│   └── raw/
├── models/
├── notebooks/
├── reports/
│   └── figures/
├── src/
├── .gitignore
├── .env.example
├── docker-compose.yaml
├── LICENSE
├── README.md
└── requirements.txt
```

Penjelasan setiap direktori:

| Direktori          | Fungsi                                               |
| ------------------ | ---------------------------------------------------- |
| `.devcontainer/`   | Konfigurasi environment GitHub Codespaces            |
| `config/`          | Parameter data, eksperimen, training, dan monitoring |
| `data/raw/`        | Snapshot asli yang diperoleh dari sumber data        |
| `data/interim/`    | Data yang telah melalui pemrosesan sementara         |
| `data/processed/`  | Data yang sudah siap digunakan untuk training        |
| `data/external/`   | Data eksternal, misalnya cuaca atau kalender         |
| `models/`          | Model, checkpoint, dan metadata hasil training       |
| `notebooks/`       | Notebook untuk EDA dan eksperimen                    |
| `reports/figures/` | Grafik dan visualisasi hasil analisis                |
| `src/`             | Source code reusable untuk pipeline proyek           |

File berukuran besar pada `data/` dan `models/` tidak dilacak oleh Git. File `.gitkeep` digunakan agar struktur direktorinya tetap tersedia.

## Development Environment

Proyek menggunakan GitHub Codespaces untuk menyediakan lingkungan pengembangan yang konsisten.

Konfigurasi utama berada pada:

```text
.devcontainer/devcontainer.json
```

Environment yang digunakan:

| Komponen              | Konfigurasi                     |
| --------------------- | ------------------------------- |
| Base image            | Microsoft Dev Containers Python |
| Python                | 3.11                            |
| Dependency manager    | pip                             |
| Dependency definition | `requirements.txt`              |
| Notebook environment  | JupyterLab                      |
| Code quality          | Ruff                            |
| Testing framework     | pytest                          |

Ekstensi Visual Studio Code yang dipasang otomatis:

* Python
* Pylance
* Jupyter
* Ruff
* YAML

Dependency Python akan dipasang otomatis melalui `postCreateCommand` ketika Codespace dibuat atau container dibangun ulang.

## Menjalankan Proyek dengan GitHub Codespaces

### 1. Membuka repository

Buka halaman repository berikut:

```text
https://github.com/Zeropeepo/MLOps-GBFS-Bike-Sharing
```

### 2. Membuat Codespace

1. Pilih tombol **Code**.
2. Buka tab **Codespaces**.
3. Pilih **Create codespace on main**.
4. Tunggu proses pembuatan container dan instalasi dependency selesai.
5. Visual Studio Code versi web akan terbuka setelah environment siap.

### 3. Memeriksa versi Python

Buka terminal Codespaces, kemudian jalankan:

```bash
python --version
```

Environment yang benar akan menampilkan Python 3.11.

### 4. Memeriksa dependency

Jalankan:

```bash
pip check
```

Jika konfigurasi berhasil, output yang diharapkan adalah:

```text
No broken requirements found.
```

### 5. Memeriksa library utama

```bash
python -c "import pandas, sklearn, jupyterlab; print('Environment ready')"
```

Output yang diharapkan:

```text
Environment ready
```

### 6. Memeriksa kualitas source code

```bash
ruff check .
```

Perintah ini memeriksa kesalahan dasar dan konsistensi source code Python.

### 7. Membuka JupyterLab

Jupyter Notebook dapat dibuka langsung menggunakan ekstensi Jupyter pada Codespaces. Alternatifnya, jalankan:

```bash
jupyter lab
```

Codespaces akan mendeteksi port Jupyter dan menawarkan akses melalui browser.

## Membangun Ulang Codespace

Container perlu dibangun ulang apabila terjadi perubahan pada:

* `.devcontainer/devcontainer.json`;
* versi Python;
* `requirements.txt`;
* ekstensi Visual Studio Code;
* perintah instalasi environment.

Langkah rebuild:

1. Tekan `Ctrl + Shift + P`.
2. Cari `Codespaces: Rebuild Container`.
3. Pilih perintah tersebut.
4. Tunggu instalasi dependency selesai.
5. Jalankan kembali `python --version` dan `pip check`.

## Menjalankan secara Lokal

Selain melalui Codespaces, repository dapat dijalankan secara lokal menggunakan Python 3.11.

Clone repository:

```bash
git clone https://github.com/Zeropeepo/MLOps-GBFS-Bike-Sharing.git
cd MLOps-GBFS-Bike-Sharing
```

Buat virtual environment:

```bash
python -m venv .venv
```

Aktifkan pada Linux atau macOS:

```bash
source .venv/bin/activate
```

Aktifkan pada Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

Instal dependency:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Validasi instalasi:

```bash
pip check
python -c "import pandas, sklearn, jupyterlab; print('Environment ready')"
```

## GitHub Flow

Proyek menggunakan GitHub Flow agar perubahan tidak langsung dilakukan pada branch stabil.

Alur yang digunakan:

1. Memperbarui branch `main`.
2. Membuat branch baru untuk satu pekerjaan atau eksperimen.
3. Melakukan perubahan pada branch tersebut.
4. Membuat commit dengan pesan yang informatif.
5. Push branch ke GitHub.
6. Membuat pull request menuju `main`.
7. Melakukan validasi dan meninjau perubahan.
8. Merge pull request setelah validasi berhasil.
9. Menghapus branch yang sudah selesai.

Contoh:

```bash
git switch main
git pull origin main
git switch -c feat/initial-eda
```

Setelah perubahan dibuat:

```bash
git add .
git commit -m "docs(eda): add initial exploratory analysis plan"
git push -u origin feat/initial-eda
```

Perubahan kemudian diajukan melalui pull request dari `feat/initial-eda` menuju `main`.

Branch `main` diperlakukan sebagai versi stabil, sedangkan branch `feat/*` digunakan untuk pengembangan fitur atau eksperimen.

## Orkestrasi Sistem dengan Docker Compose

File [docker-compose.yaml](docker-compose.yaml) menjalankan layanan inferensi model, server metadata MLflow, dan object storage MinIO dalam satu jaringan bridge bernama `gbfs-bridge-network`.

```mermaid
flowchart TD
    Client["Client"] -->|"http://127.0.0.1:8000"| API["api-service (FastAPI)"]
    Client -->|"http://127.0.0.1:5000"| MLFLOW["mlflow-server (MLflow)"]
    Client -->|"http://127.0.0.1:9001"| MINIO["minio (S3 Storage)"]

    API -->|"http://mlflow-server:5000"| MLFLOW
    API -.->|"depends_on: service_healthy"| MLFLOW
    MLFLOW --- VOL_MLFLOW[("gbfs-mlflow-data")]
    MINIO --- VOL_MINIO[("gbfs-minio-data")]
```

Layanan yang berjalan:

| Layanan | Port host | Fungsi | Volume persisten |
| --- | --- | --- | --- |
| `mlflow-server` | `127.0.0.1:5000` | Server tracking eksperimen dan Model Registry | `gbfs-mlflow-data` (`/mlflow`) |
| `api-service` | `127.0.0.1:8000` | REST API inferensi ketersediaan sepeda 30 menit ke depan | Stateless (menarik model via HTTP) |
| `minio` | `127.0.0.1:9000`, `9001` | Object storage S3-compatible untuk remote DVC | `gbfs-minio-data` (`/data`) |

Container `api-service` menunggu `mlflow-server` berstatus `healthy` sebelum startup, lalu memuat model `models:/GBFSBikeAvailabilityRegressor/Production` melalui DNS internal `http://mlflow-server:5000`.

### Menjalankan seluruh sistem

Salin konfigurasi default jika belum memiliki `.env`, pastikan daemon Docker aktif, lalu jalankan seluruh layanan dengan satu perintah:

```bash
cp -n .env.example .env
docker compose up -d
```

Periksa status container dan healthcheck masing-masing layanan:

```bash
docker compose ps
```

### Pengujian komunikasi layanan dan inferensi

Cek kesiapan API dan metadata model yang ditarik dari `mlflow-server`:

```bash
curl -s http://127.0.0.1:8000/health | jq .
curl -s http://127.0.0.1:8000/model-info | jq .
```

Kirim satu observasi stasiun ke endpoint `/predict`:

```bash
curl -s -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "station_id": "66db8813-0aca-416b",
    "capacity": 19.0,
    "num_bikes_available": 2.0,
    "num_docks_available": 15.0,
    "collected_hour_utc": 12.0,
    "collected_day_of_week_utc": 3.0,
    "is_weekend_utc": 0.0,
    "bike_availability_ratio": 0.105,
    "dock_availability_ratio": 0.789,
    "previous_num_bikes_available": 2.0,
    "previous_num_docks_available": 15.0
  }' | jq .
```

Contoh respons `/predict` yang terverifikasi pada model versi 3:

```json
{
  "model_uri": "models:/GBFSBikeAvailabilityRegressor/Production",
  "model_name": "GBFSBikeAvailabilityRegressor",
  "model_version": "3",
  "predictions": [
    {
      "station_id": "66db8813-0aca-416b",
      "predicted_num_bikes_30m": 1.53,
      "predicted_num_docks_30m": 15.4
    }
  ]
}
```

Dokumentasi OpenAPI tersedia di `http://127.0.0.1:8000/docs`, MLflow UI di `http://127.0.0.1:5000`, dan MinIO Console di `http://127.0.0.1:9001`.

### Menghentikan sistem

Hentikan container tanpa menghapus volume persisten:

```bash
docker compose down
```

Hentikan container sekaligus hapus volume penyimpanan:

```bash
docker compose down -v
```

## Reproducibility

Reproducibility diterapkan melalui:

* penggunaan Python 3.11 yang didefinisikan pada `devcontainer.json`;
* dependency dengan versi spesifik pada `requirements.txt`;
* instalasi dependency secara otomatis;
* struktur direktori yang konsisten;
* konfigurasi proyek yang dipisahkan dari source code;
* data dan model berukuran besar tidak disimpan langsung di Git;
* perubahan proyek dilacak melalui branch, commit, dan pull request.

Dengan pendekatan ini, pengguna lain dapat membuka repository melalui Codespaces dan memperoleh environment yang sama tanpa melakukan konfigurasi manual dari awal.

## Status Proyek

Proyek saat ini telah mencakup pipeline data, eksperimen model, registry, otomatisasi training, dan orkestrasi layanan inferensi via Docker Compose.

Komponen yang telah disiapkan:

* [x] Repository GitHub dan alur kerja GitHub Flow
* [x] `.gitignore`, `.dockerignore`, dan `.env.example`
* [x] Pengambilan snapshot GBFS terjadwal dan validasi preprocessing
* [x] Versioning dataset dan metadata model dengan DVC dan MinIO
* [x] Tracking eksperimen dan Model Registry dengan MLflow
* [x] Validasi dataset anti-kebocoran kronologis dan otomatisasi CI/CD
* [x] API inferensi FastAPI dan orkestrasi multi-container dengan Docker Compose

Komponen yang belum diimplementasikan:

* [ ] Initial exploratory data analysis
* [ ] Monitoring drift data dan performa model di produksi

## Lisensi

Source code proyek ini menggunakan [Apache-2.0 license](LICENSE).

Data Citi Bike dan sumber data eksternal lainnya tetap mengikuti ketentuan penggunaan dari masing-masing penyedia data.
