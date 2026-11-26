"""Build the LK-07 model registry evidence report."""

from pathlib import Path
from tempfile import NamedTemporaryFile

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle
from PIL import Image as PILImage

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "reports/model_registry_report.pdf"
BLACK = colors.black
PALE = colors.HexColor("#f5f5f5")
BORDER = colors.HexColor("#b8b8b8")


def table_style(rows: int, highlight_row: int | None = None) -> TableStyle:
    commands = [
        ("BACKGROUND", (0, 0), (-1, 0), BLACK),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 8),
        ("LEADING", (0, 0), (-1, -1), 11),
        ("GRID", (0, 0), (-1, -1), 0.35, BORDER),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
    ]
    for row in range(1, rows):
        commands.append(
            ("BACKGROUND", (0, row), (-1, row), colors.white if row % 2 else PALE)
        )
    if highlight_row is not None:
        commands.extend(
            [
                ("BACKGROUND", (0, highlight_row), (-1, highlight_row), colors.HexColor("#e6e6e6")),
                ("FONTNAME", (0, highlight_row), (-1, highlight_row), "Helvetica-Bold"),
            ]
        )
    return TableStyle(commands)


def build() -> None:
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(name="TitleBlue", parent=styles["Title"], textColor=BLACK, fontSize=22, leading=27, alignment=TA_CENTER, spaceAfter=8))
    styles.add(ParagraphStyle(name="SubTitle", parent=styles["Normal"], alignment=TA_CENTER, textColor=colors.HexColor("#444444"), fontSize=10, leading=14, spaceAfter=18))
    styles.add(ParagraphStyle(name="SectionBlue", parent=styles["Heading2"], textColor=BLACK, fontSize=14, leading=18, spaceBefore=10, spaceAfter=6))
    styles.add(ParagraphStyle(name="Small", parent=styles["BodyText"], fontSize=8.5, leading=12))

    story = [
        Paragraph("Laporan Teknis Model Registry", styles["TitleBlue"]),
        Paragraph("Versioning, transisi stage, lineage DVC, dan kesiapan inferensi | 4 November 2026", styles["SubTitle"]),
        Paragraph("Ringkasan keputusan", styles["SectionBlue"]),
        Paragraph("Empat versi tercatat di MLflow Registry. Kandidat v4 memakai konfigurasi berbeda dari baseline dan memperoleh mean RMSE 3.381669. Versi 2 dan 3 seri pada presisi enam desimal. V3 dipertahankan sebagai rilis yang dipilih dalam laporan eksperimen LK-06. Versi 3 telah dipindahkan dari None ke Staging lalu Production, dan model Production berhasil dimuat serta menghasilkan prediksi.", styles["BodyText"]),
        Paragraph("Perbandingan versi dan alasan pemilihan", styles["SectionBlue"]),
    ]
    versions = [
        ["Versi", "Parameter utama", "Bikes RMSE", "Docks RMSE", "Mean RMSE", "Keputusan"],
        ["1", "200 / 16 / 2", "3.784177", "3.677250", "3.730714", "Baseline awal"],
        ["2", "200 / 16 / 2", "3.449076", "3.302842", "3.375959", "Setara v3*"],
        ["3", "200 / 16 / 2", "3.449076", "3.302842", "3.375959", "Production"],
        ["4", "250 / 16 / 2", "3.456059", "3.307279", "3.381669", "Kandidat baru"],
    ]
    t = Table(versions, colWidths=[15 * mm, 35 * mm, 27 * mm, 27 * mm, 27 * mm, 36 * mm], repeatRows=1)
    t.setStyle(table_style(len(versions), highlight_row=3))
    rationale = (
        "Kriteria utama pemilihan adalah mean RMSE pada split validasi kronologis yang sama. Nilai lebih rendah menunjukkan galat prediksi lebih kecil. "
        "V2 dan v3 memakai konfigurasi identik, yaitu 200 trees, max_depth 16, dan min_samples_leaf 2. Skor keduanya sama pada enam desimal. "
        "Nilai penuh v2 hanya lebih rendah 0.0000000000000004, selisih yang tidak bermakna secara praktis. V3 dipertahankan karena itulah versi LK-06 yang ditetapkan sebagai kandidat rilis dan kemudian dipromosikan. "
        "Dibanding baseline v1, mean RMSE v3 turun 0.354755 atau sekitar 9.5 persen. RMSE bikes turun 0.335101 dan RMSE docks turun 0.374408. "
        "Kandidat v4 mengubah n_estimators dari 200 menjadi 250, sementara parameter lain dan data evaluasi tetap sama. Hasilnya justru memburuk pada kedua target: RMSE bikes naik 0.006983, RMSE docks naik 0.004437, dan mean RMSE naik 0.005710 atau sekitar 0.17 persen. Karena tujuan eksperimen adalah meminimalkan galat, v4 tidak menggantikan v3."
    )
    story += [t, Spacer(1, 3 * mm), Paragraph(rationale, styles["Small"]), Paragraph("Bukti perbandingan eksperimen MLflow", styles["SectionBlue"])]

    screenshot = ROOT / "reports/mlflow_screenshots/model_comparison_v3_v4_2026-11-04.png"
    with NamedTemporaryFile(suffix=".png", delete=False) as cropped_screenshot:
        cropped_screenshot_path = Path(cropped_screenshot.name)
        with PILImage.open(screenshot) as original:
            original.crop((56, 0, 700, 300)).save(cropped_screenshot_path)
    image = Image(str(cropped_screenshot_path), width=160 * mm, height=74.5 * mm)
    image.hAlign = "CENTER"
    story += [image, Paragraph("Perbandingan langsung di MLflow antara run registry-candidate-250-trees (v4, kolom kiri) dan random-forest-2 (v3 Production, kolom kanan). Mean RMSE v4 adalah 3.382, sedangkan v3 adalah 3.376.", styles["Small"]), PageBreak()]

    story += [
        Paragraph("Transisi stage dan metadata Registry", styles["SectionBlue"]),
        Paragraph("<b>Registered model:</b> GBFSBikeAvailabilityRegressor<br/><b>Versi Production:</b> 3<br/><b>Run ID:</b> 7a1a6c9ab27a44378c36b69a6072f9e3<br/><b>Stage path:</b> None -&gt; Staging -&gt; Production<br/><b>URI inferensi:</b> models:/GBFSBikeAvailabilityRegressor/Production", styles["BodyText"]),
        Spacer(1, 3 * mm),
        Paragraph("Transisi dilakukan melalui MlflowClient. V3 diberi deskripsi berisi metrik dan run ID serta tag selected=true dan selection_metric=mean_rmse. V4 dipertahankan sebagai kandidat. Status stage akhir diverifikasi melalui API MlflowClient. Screenshot UI Registry baru menampilkan kolom Version, Registered at, Created by, Tags, Aliases, dan Description. Tampilan ini tidak menampilkan Stage atau Run ID.", styles["BodyText"]),
        Paragraph("Status versi menurut API MLflow setelah transisi", styles["Heading3"]),
    ]
    stage_rows = [
        ["Versi", "Stage saat ini", "Run ID"],
        ["1", "None", "2503163912f948dd9fbb51697211e2ba"],
        ["2", "None", "5399112490154e298cd725fc823b61da"],
        ["3", "Production", "7a1a6c9ab27a44378c36b69a6072f9e3"],
        ["4", "None", "4335863e317b4d71a7fbee7fafb04d64"],
    ]
    t = Table(stage_rows, colWidths=[20 * mm, 35 * mm, 119 * mm], repeatRows=1)
    t.setStyle(table_style(len(stage_rows), highlight_row=3))
    story += [t, Paragraph("Lineage metadata melalui DVC", styles["SectionBlue"]), Paragraph("Pointer DVC: <b>models/production_model.yaml.dvc</b>. YAML yang dirujuk menghubungkan versi Registry dan run ID dengan source URI, parameter, metrik, hash feature table, serta hash pointer data terproses dan mentah.", styles["BodyText"])]
    lineage = [
        ["Referensi", "SHA-256 / nilai"],
        ["Model version", "GBFSBikeAvailabilityRegressor : 3"],
        ["data/processed.dvc", "0a360bb41383b840b38e44bfc18a1a284e955b57f63ddab1ebfc35dac04cb9d2"],
        ["data/raw.dvc", "960876cb836aa777691a316fb4d20dd3bc6d5b676830dde1ae86a77565281758"],
        ["Feature table", "005a8b2607e5f434e4c0d285324e5ae43d7dbe6d584302b1a632e55f274b27b0"],
    ]
    t = Table(lineage, colWidths=[45 * mm, 129 * mm], repeatRows=1)
    t.setStyle(table_style(len(lineage)))
    story += [t, Paragraph("DVC melaporkan data dan pipeline up to date. Simpan pointer di Git. Jalankan dvc push jika remote tersedia untuk menyimpan object metadata di remote.", styles["Small"]), Paragraph("Uji kesiapan inferensi", styles["SectionBlue"]), Paragraph("Skrip src/modeling/infer_registry.py memuat URI Production dengan mlflow.pyfunc.load_model, memilih satu baris fitur dengan 14 kolom sesuai signature model, lalu memanggil predict.", styles["BodyText"])]
    inference = [
        ["Pemeriksaan", "Hasil"],
        ["Model URI", "models:/GBFSBikeAvailabilityRegressor/Production"],
        ["Input contoh", "capacity=19, bikes=2, docks=15, satu station_id"],
        ["Prediksi bikes +30m", "1.714575"],
        ["Prediksi docks +30m", "15.240376"],
    ]
    t = Table(inference, colWidths=[43 * mm, 131 * mm], repeatRows=1)
    t.setStyle(table_style(len(inference)))
    story += [t, Spacer(1, 1 * mm), Paragraph("Promosi stage tidak melatih ulang model. Untuk memakai data GBFS baru: ingest, preprocess, perbarui DVC, latih dan evaluasi, lalu promosikan jika metriknya memenuhi kriteria.", styles["Small"])]

    registry_screenshot = ROOT / "reports/mlflow_screenshots/registry_versions_stage_2026-11-04.png"
    registry_image = Image(str(registry_screenshot), width=174 * mm, height=87 * mm)
    registry_image.hAlign = "CENTER"
    story += [PageBreak(), Paragraph("Bukti tampilan Model Registry MLflow", styles["SectionBlue"]), registry_image, Paragraph("Screenshot UI Registry baru memperlihatkan kolom Version, Registered at, Created by, Tags, Aliases, dan Description. UI ini tidak menampilkan Stage atau Run ID. Status Production v3 dan None untuk v1, v2, serta v4 dicatat terpisah berdasarkan verifikasi API MLflow.", styles["Small"])]

    doc = SimpleDocTemplate(str(OUTPUT), pagesize=A4, rightMargin=18 * mm, leftMargin=18 * mm, topMargin=17 * mm, bottomMargin=21 * mm, title="Laporan Teknis Model Registry LK-07", author="MLOps GBFS Bike-Sharing")
    doc.build(story)
    cropped_screenshot_path.unlink(missing_ok=True)
    print(OUTPUT)


if __name__ == "__main__":
    build()
