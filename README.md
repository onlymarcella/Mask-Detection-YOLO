# FaceGuard YOLO — Deteksi Masker pada Wajah

Proyek Computer Vision untuk mendeteksi wajah yang **menggunakan masker** dan
**tidak menggunakan masker** menggunakan Ultralytics YOLO26.

## Permasalahan

Pada laboratorium, klinik, ruang produksi, atau area tertentu yang mewajibkan
alat pelindung diri, pemeriksaan masker secara manual sulit dilakukan secara
konsisten ketika jumlah orang meningkat.

Model ini menjadi alat bantu penyaringan visual. Sistem menerima gambar, video,
atau webcam, lalu menghasilkan:

- bounding box pada area wajah;
- label `mask` atau `no_mask`;
- confidence score;
- jumlah deteksi per kelas.

Model **tidak mengenali identitas seseorang** dan tidak melakukan face
recognition.

## Fungsi dan Fitur

1. Mengunduh dataset wajah bermasker secara otomatis.
2. Memvalidasi gambar dan label YOLO.
3. Membagi dataset menjadi train, validation, dan test.
4. Menampilkan distribusi data dan contoh anotasi.
5. Melatih YOLO26n menggunakan transfer learning.
6. Menghitung precision, recall, mAP@0.50, dan mAP@0.50:0.95.
7. Menampilkan learning curve, confusion matrix, dan hasil prediksi.
8. Menerima gambar pengguna untuk inferensi.
9. Mendukung gambar, folder, video, dan webcam melalui CLI.
10. Mengekspor model ke ONNX.

## Struktur Repository

```text
yolo-face-mask-detection/
├── notebooks/
│   └── YOLO_Deteksi_Masker_Wajah.ipynb
├── src/
│   ├── train.py
│   └── predict.py
├── data/
│   └── README.md
├── docs/
│   └── .gitkeep
├── requirements.txt
├── .gitignore
├── LICENSE
└── README.md
```

Folder dataset, bobot model, dan `runs/` dibuat ketika notebook dijalankan dan
tidak dimasukkan ke Git.

## Instalasi

### Google Colab

1. Buka `notebooks/YOLO_Deteksi_Masker_Wajah.ipynb`.
2. Pilih **Runtime → Change runtime type → T4 GPU**.
3. Jalankan seluruh sel secara berurutan.

### Lokal

```bash
git clone https://github.com/USERNAME/yolo-face-mask-detection.git
cd yolo-face-mask-detection

python -m venv .venv

# Windows
.venv\Scripts\activate

# Linux/macOS
source .venv/bin/activate

pip install -r requirements.txt
jupyter notebook notebooks/YOLO_Deteksi_Masker_Wajah.ipynb
```

## Cara Kerja

```mermaid
flowchart LR
    A[Gambar atau video] --> B[Resize dan normalisasi]
    B --> C[YOLO26 backbone + neck]
    C --> D[Detection head]
    D --> E[Bounding box wajah]
    D --> F[Mask / No Mask]
    D --> G[Confidence score]
    E --> H[Rekap jumlah]
    F --> H
```

### Alur Training

1. Dataset diunduh dari GitHub.
2. Pasangan gambar dan label divalidasi.
3. Data dibagi 80% train, 10% validation, dan 10% test.
4. Bobot `yolo26n.pt` digunakan sebagai titik awal transfer learning.
5. Bobot terbaik dipilih dari performa validation.
6. Model terbaik dievaluasi pada test set.
7. Model digunakan untuk prediksi dan diekspor ke ONNX.

## Training melalui CLI

Dataset perlu disiapkan terlebih dahulu melalui notebook.

```bash
python src/train.py \
  --data datasets/face_mask_yolo/data.yaml \
  --model yolo26n.pt \
  --epochs 30 \
  --imgsz 640
```

## Prediksi

### Gambar

```bash
python src/predict.py \
  --weights runs/face_mask_yolo/train/weights/best.pt \
  --source contoh.jpg \
  --conf 0.25
```

### Webcam Lokal

```bash
python src/predict.py \
  --weights runs/face_mask_yolo/train/weights/best.pt \
  --source 0 \
  --conf 0.25
```

## Tampilan Hasil

Setelah notebook selesai dijalankan, file berikut dihasilkan:

```text
docs/dataset_sample.png
docs/results.png
docs/confusion_matrix.png
docs/PR_curve.png
docs/prediction_sample.jpg
docs/metrics_summary.json
docs/prediction_counts.csv
```

Tambahkan hasil tersebut ke README setelah training:

```markdown
![Sampel data](docs/dataset_sample.png)
![Kurva training](docs/results.png)
![Confusion matrix](docs/confusion_matrix.png)
![Contoh prediksi](docs/prediction_sample.jpg)
```

Nilai metrik sengaja tidak ditulis sebelum training agar dokumentasi tidak
menampilkan hasil yang dibuat-buat.

## Interpretasi Metrik

- **Precision**: proporsi prediksi yang benar dari seluruh prediksi model.
- **Recall**: proporsi objek sebenarnya yang berhasil ditemukan.
- **mAP@0.50**: rata-rata Average Precision pada IoU 0.50.
- **mAP@0.50:0.95**: rata-rata AP pada beberapa ambang IoU yang lebih ketat.

## Keterbatasan

- Masker yang sangat kecil, tertutup, atau berada pada sudut ekstrem dapat
  terlewat.
- Dataset dapat mengandung ketidakseimbangan kondisi pencahayaan, sudut kamera,
  dan karakteristik wajah.
- Model tidak boleh digunakan untuk mengidentifikasi orang.
- Prediksi perlu diverifikasi manusia sebelum dijadikan dasar tindakan.
- Untuk implementasi nyata, lakukan pengujian dengan data lokal dari kamera dan
  lingkungan target.

## Dataset dan Teknologi

- Dataset: https://github.com/archie9211/Mask-Detection-Dataset
- Ultralytics: https://docs.ultralytics.com/
- YOLO26: https://docs.ultralytics.com/models/yolo26/

Periksa lisensi framework dan hak penggunaan gambar sebelum penggunaan
komersial.
