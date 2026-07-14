# Dataset

Dataset tidak disertakan di repository agar ukuran Git tetap kecil.

Notebook akan mengunduh:

- Repository: `archie9211/Mask-Detection-Dataset`
- Kelas:
  - `0 = mask`
  - `1 = no_mask`

Notebook kemudian memvalidasi pasangan gambar-label, membagi data menjadi
train/validation/test, dan membuat struktur dataset Ultralytics YOLO.

Catatan: lisensi kode proyek ini tidak otomatis mengubah hak penggunaan gambar
pada dataset. Periksa lisensi dan kredit sumber dataset sebelum penggunaan di
luar pembelajaran.
