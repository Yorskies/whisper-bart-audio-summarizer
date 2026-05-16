# Sistem Transkripsi dan Peringkasan Audio

Repositori ini berisi aplikasi web berbasis FastAPI dengan akselerasi GPU untuk melakukan transkripsi audio otomatis, diarisasi pembicara, dan peringkasan cerdas. Proyek ini mengintegrasikan model pembelajaran mesin mutakhir termasuk Faster-Whisper, Silero VAD, BART, dan opsional Mistral 7B melalui LLaMA.cpp.

**Catatan:** File dan bobot model berukuran besar (BART, Mistral GGUF, Whisper) sengaja dihapus dari repositori ini untuk menghindari ukuran unggahan yang terlalu besar dan menjaga repositori tetap ringan. Instruksi untuk mengunduh model-model tersebut disediakan di bawah ini.

## Arsitektur Inti

Sistem memproses file audio yang masuk melalui alur (pipeline) modular yang terdiri dari beberapa tahap:

1. **Pra-pemrosesan Audio**
   Mengonversi berbagai format audio dan menormalisasi laju sampel (sample rate) menjadi 16kHz menggunakan FFmpeg.
2. **Deteksi Aktivitas Suara (VAD)**
   Menyaring keheningan dan segmen non-suara menggunakan Silero VAD. Hal ini secara signifikan meningkatkan akurasi pengenalan suara dan mengurangi beban komputasi.
3. **Pengenalan Suara (ASR)**
   Mentranskripsikan audio yang telah diproses menjadi teks dengan tingkat presisi tinggi menggunakan Faster-Whisper (mesin CTranslate2). Tahap ini mencakup deteksi bahasa secara otomatis.
4. **Diarisasi Pembicara (Opsional)**
   Mengidentifikasi dan memisahkan pembicara yang berbeda dalam audio menggunakan *embedding* SpeechBrain dan algoritma SpectralCluster.
5. **Peringkasan**
   Menyingkat transkrip yang dihasilkan menjadi ringkasan yang padat menggunakan model BART yang telah disesuaikan (fine-tuned). Sistem secara otomatis merutekan teks ke model spesifik sesuai bahasa (mendukung bahasa Inggris dan bahasa Indonesia).
6. **Penyempurnaan LLM (Opsional)**
   Menyempurnakan ringkasan dan mengekstrak poin-poin terstruktur menggunakan Large Language Model lokal (Mistral 7B GGUF melalui llama.cpp atau *backend* Ollama).

## Teknologi yang Digunakan

* **Kerangka Kerja Backend:** FastAPI, Uvicorn, Python
* **Speech-to-Text:** Faster-Whisper, CTranslate2
* **Pemrosesan Audio:** Silero-VAD, Pydub, Soundfile
* **Diarisasi:** SpeechBrain, SpectralCluster
* **NLP Peringkasan:** Hugging Face Transformers (BART)
* **Integrasi LLM:** llama-cpp-python, Ollama

## Panduan Instalasi

### 1. Persiapan Lingkungan
Pastikan Anda telah menginstal Python 3.9+ dan FFmpeg pada sistem Anda. FFmpeg harus ditambahkan ke dalam variabel lingkungan (environment variables) sistem Anda.

Buat lingkungan virtual (virtual environment) dan instal dependensi yang diperlukan:
```bash
python -m venv venv
source venv/bin/activate  # Untuk Windows gunakan: venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Konfigurasi Model
Karena file model tidak disertakan, Anda harus menyediakannya secara manual sebelum menjalankan aplikasi.

* **Model ASR:** Faster-Whisper akan secara otomatis mengunduh ukuran model yang ditentukan (ditentukan dalam konfigurasi) pada saat pertama kali dijalankan.
* **Model Peringkasan:** Letakkan model Hugging Face BART Anda di dalam direktori `models`. Struktur yang diharapkan adalah:
  * `models/bart-large-xsum` untuk peringkasan bahasa Inggris.
  * `models/bart-id-indosum` untuk peringkasan bahasa Indonesia.
* **Penyempurna LLM (Opsional):** Anda dapat mengunduh model Mistral 7B Instruct GGUF menggunakan skrip unduhan yang disertakan:
  ```bash
  python dw.py --quant q5
  ```

### 3. Konfigurasi Aplikasi
Konfigurasikan pengaturan aplikasi menggunakan file `.env` di direktori utama. Anda dapat menyesuaikan jalur (paths), mengaktifkan/menonaktifkan akselerasi perangkat keras (CUDA/CPU), memilih ukuran model, dan mengaktifkan tahapan alur tertentu (seperti Diarisasi atau Penyempurna LLM) agar sesuai dengan kemampuan perangkat keras Anda. Rujuk ke `app/config.py` untuk melihat semua variabel lingkungan yang tersedia.

### 4. Menjalankan Server
Mulai server FastAPI menggunakan Uvicorn:
```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```
Setelah server berjalan, Anda dapat mengakses antarmuka web pada `http://localhost:8000`.

## API Endpoints

Aplikasi ini menyediakan antarmuka web grafis dan API JSON terprogram:

* `GET /`: Menyajikan antarmuka web untuk mengunggah atau merekam audio.
* `POST /upload-audio/`: Memproses file audio yang diunggah dan mengembalikan halaman hasil HTML.
* `POST /record-audio/`: Memproses audio yang direkam langsung dari mikrofon peramban (browser).
* `POST /api/process`: Endpoint JSON yang menerima file audio dan mengembalikan transkripsi, ringkasan, diarisasi, serta waktu pemrosesan. Sangat ideal untuk integrasi dengan aplikasi klien eksternal.

## Fitur Utama

* Arsitektur modular yang memungkinkan komponen individual (VAD, Diarisasi, LLM) untuk diaktifkan/dinonaktifkan berdasarkan kebutuhan dan batasan perangkat keras.
* Dukungan akselerasi GPU bawaan melalui CUDA untuk Faster-Whisper dan LLaMA.cpp.
* Metrik pemrosesan waktu nyata (real-time) dan laporan waktu eksekusi untuk setiap tahap alur kerja.
* Dukungan peringkasan dalam dua bahasa (bahasa Inggris dan bahasa Indonesia).
