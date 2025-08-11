import gradio as gr
from utils import load_model, load_references, transcribe_audio, get_random_reference

# Muat model dan referensi sekali saja saat aplikasi dimulai
print("Inisialisasi aplikasi...")
transcription_pipeline = load_model()
reference_texts = load_references()
print("Inisialisasi selesai.")

def process_transcription(audio_input):
    """
    Fungsi utama yang dipanggil oleh Gradio untuk memproses audio.
    """
    if audio_input is None:
        return "Mohon rekam suara Anda atau unggah file audio terlebih dahulu."
    
    # audio_input adalah path ke file audio temporer yang dibuat oleh Gradio
    transcribed_text = transcribe_audio(transcription_pipeline, audio_input)
    return transcribed_text

def update_reference_text(selection):
    """
    Memperbarui kotak teks referensi berdasarkan pilihan dari dropdown.
    """
    return selection

# Membangun Antarmuka Gradio menggunakan Blocks
with gr.Blocks(theme=gr.themes.Soft()) as demo:
    gr.Markdown(
        """
        # 🎙️ Aplikasi Transkripsi Al-Quran
        Aplikasi ini menggunakan model fine-tune Whisper untuk mentranskripsi bacaan ayat Al-Quran.
        Anda bisa menampilkan teks acuan, lalu merekam suara Anda atau mengunggah file audio untuk ditranskripsi.
        """
    )

    with gr.Row():
        with gr.Column(scale=1):
            gr.Markdown("### 📜 Teks Acuan")
            reference_display = gr.Textbox(
                label="Teks untuk dibaca",
                value=get_random_reference(reference_texts),
                lines=5,
                interactive=False
            )
            with gr.Row():
                random_button = gr.Button("🔄 Tampilkan Teks Acak")
            
            reference_selector = gr.Dropdown(
                label="Pilih Teks Acuan",
                choices=reference_texts,
                interactive=True
            )

        with gr.Column(scale=2):
            gr.Markdown("### 🎤 Input Audio & Hasil Transkripsi")
            # Komponen audio yang mendukung rekaman mic dan unggah file
            audio_input = gr.Audio(
                sources=["microphone", "upload"],
                type="filepath",
                label="Rekam Suara atau Unggah File (WAV/MP3)",
                format="wav" # Format rekaman dari mikrofon
            )
            
            transcribe_button = gr.Button("✨ Transkripsikan!", variant="primary")
            
            transcription_output = gr.Textbox(
                label="Hasil Transkripsi Model",
                lines=5,
                interactive=False,
                placeholder="Hasil akan muncul di sini..."
            )

    # Menghubungkan Aksi dengan Fungsi
    transcribe_button.click(
        fn=process_transcription,
        inputs=audio_input,
        outputs=transcription_output
    )
    
    random_button.click(
        fn=lambda: get_random_reference(reference_texts),
        inputs=None,
        outputs=reference_display
    )
    
    reference_selector.change(
        fn=update_reference_text,
        inputs=reference_selector,
        outputs=reference_display
    )

if __name__ == "__main__":
    demo.launch(debug=True)
