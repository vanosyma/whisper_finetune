import torch
from transformers import pipeline
import pandas as pd
import random

MODEL_NAME = "vanosyma/whisper-small-quran"
REFERENCE_FILE = "data/reference.csv"

def load_model():
    """
    Memuat model speech recognition dari Hugging Face.
    Menggunakan CUDA jika tersedia, jika tidak menggunakan CPU.
    """
    print("Mencoba memuat model...")
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    try:
        pipe = pipeline(
            "automatic-speech-recognition",
            model=MODEL_NAME,
            device=device
        )
        print("Model berhasil dimuat.")
        return pipe
    except Exception as e:
        print(f"Gagal memuat model: {e}")
        return None

def load_references():
    """
    Memuat teks referensi dari file CSV.
    Menggabungkan kolom surah, ayat, dan teks untuk ditampilkan.
    """
    try:
        df = pd.read_csv(REFERENCE_FILE)
        # Membuat format teks yang lebih mudah dibaca untuk dropdown
        df['formatted_text'] = df.apply(
            lambda row: f"QS {row['surah']}:{row['ayat']} - {row['text']}",
            axis=1
        )
        print("File referensi berhasil dimuat.")
        return df['formatted_text'].tolist()
    except FileNotFoundError:
        print(f"Error: File '{REFERENCE_FILE}' tidak ditemukan.")
        return ["File referensi tidak ditemukan."]
    except Exception as e:
        print(f"Gagal memuat referensi: {e}")
        return [f"Gagal memuat referensi: {e}"]

def transcribe_audio(pipe, audio_path):
    """
    Menerima pipeline model dan path file audio, lalu mengembalikan hasil transkripsi.
    """
    if not pipe or not audio_path:
        return "Model tidak siap atau tidak ada input audio."

    print(f"Memproses transkripsi untuk: {audio_path}")
    try:
        # Pipeline akan menangani format audio (wav/mp3)
        prediction = pipe(audio_path)
        print("Transkripsi selesai.")
        return prediction["text"]
    except Exception as e:
        print(f"Terjadi error saat transkripsi: {e}")
        return f"Error: {e}"

def get_random_reference(references):
    """
    Mengambil satu teks referensi secara acak dari daftar.
    """
    if references and len(references) > 1:
        return random.choice(references)
    return "Tidak ada referensi tersedia."
