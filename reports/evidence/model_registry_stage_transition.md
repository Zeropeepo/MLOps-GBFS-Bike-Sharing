# Bukti transisi stage Registry (LK-07)

Tanggal pemeriksaan: 4 November 2026

Registry: `GBFSBikeAvailabilityRegressor`

| Versi | Status setelah transisi | Mean RMSE | Run ID |
| --- | --- | ---: | --- |
| 1 | None | 3.730714 | `2503163912f948dd9fbb51697211e2ba` |
| 2 | None | 3.375959 | `5399112490154e298cd725fc823b61da` |
| 3 | Production | 3.375959 | `7a1a6c9ab27a44378c36b69a6072f9e3` |
| 4 | None | 3.381669 | `4335863e317b4d71a7fbee7fafb04d64` |

V3 dipindahkan menggunakan `src/modeling/promote_model.py`, yang menjalankan
transisi berurutan dari `Staging` ke `Production`. Status stage akhir dikonfirmasi
melalui API MLflow. Screenshot UI Registry baru menampilkan kolom Version,
Registered at, Created by, Tags, Aliases, dan Description. UI tersebut tidak
menampilkan Stage atau Run ID. V4 tetap None karena hasil validasinya lebih
buruk. Daftar versi dapat diperiksa di
`http://127.0.0.1:5000/#/models/GBFSBikeAvailabilityRegressor`.
