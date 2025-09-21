import torchaudio as ta
from chatterbox.tts import ChatterboxTTS
import torch
import warnings
import time
import sounddevice as sd
import re
import gc
import os

# Suppress warnings for cleaner output
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

def optimize_for_speed():
    """Apply various optimizations for faster inference"""
    # Set PyTorch to use mixed precision for faster computation
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    
    # Enable cudnn benchmarking for faster convolutions
    torch.backends.cudnn.benchmark = True
    
    # Set memory fraction to avoid OOM
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        # Use 90% of available GPU memory
        torch.cuda.set_per_process_memory_fraction(0.9)

def chunk_text(text, max_words=15):
    """Split text into smaller chunks for processing"""
    sentences = re.split(r'(?<=[.!?]) +', text)
    chunks = []
    for sentence in sentences:
        words = sentence.split()
        for i in range(0, len(words), max_words):
            chunk = " ".join(words[i:i+max_words])
            if chunk.strip():
                chunks.append(chunk)
    return chunks

def generate_and_play_chunks(model, text, audio_prompt_path=None, save_chunks=True, output_dir="chunks", concat_filename="full_output.wav"):
    """Generate and play audio in chunks with real-time playback"""
    chunks = chunk_text(text)
    sr = model.sr

    os.makedirs(output_dir, exist_ok=True)
    all_audio = []

    print(f"\n🔄 Generating and playing {len(chunks)} chunks...\n")

    for i, chunk in enumerate(chunks):
        print(f"🎙️  Chunk {i+1}/{len(chunks)}: {chunk}")
        start_time = time.time()
        
        try:
            # Generate audio
            wav = model.generate(chunk, audio_prompt_path=audio_prompt_path)
            wav = wav.cpu()
            audio_np = wav.numpy().squeeze()
            
            # Play in real time
            print(f"🔊 Playing chunk {i+1}...")
            with sd.OutputStream(samplerate=sr, channels=1, dtype='float32') as stream:
                stream.write(audio_np.astype('float32'))

            # Save chunk
            if save_chunks:
                chunk_path = os.path.join(output_dir, f"chunk_{i+1}.wav")
                ta.save(chunk_path, wav, sr)
                print(f"💾 Saved {chunk_path}")

            all_audio.append(wav)
            
            end_time = time.time()
            print(f"✅ Chunk {i+1} completed in {end_time - start_time:.2f}s")

            # Clear GPU memory between chunks
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                gc.collect()

        except Exception as e:
            print(f"❌ Error in chunk {i+1}: {e}")

    # Save concatenated audio
    if all_audio:
        full_audio = torch.cat(all_audio, dim=1)
        ta.save(concat_filename, full_audio, sr)
        print(f"\n🔗 Saved full concatenated audio to {concat_filename}")

def main():
    # Check device and apply optimizations
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"🚀 Using device: {device}")
    
    if device == "cuda":
        print(f"🎮 GPU: {torch.cuda.get_device_name()}")
        print(f"💾 GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
        optimize_for_speed()

    try:
        print("\n📥 Loading ChatterboxTTS model...")
        model = ChatterboxTTS.from_pretrained(device=device)
        print("✅ Model loaded successfully!")

        # Note: torch.compile() is not used due to compatibility issues with ChatterboxTTS
        # The model is already optimized for CUDA performance

        # Input text
        text = (
            "Hello, my name is Imran Khan and I am a Voice of AI from the company Tech Dot Global. "
            "I am here to help you with your questions and concerns. "
            "Let's explore the future of AI together."
        )

        AUDIO_PROMPT_PATH = "Imran_Khan.wav"
        print(f"\n🎤 Starting real-time audio generation...")

        generate_and_play_chunks(
            model,
            text,
            audio_prompt_path=AUDIO_PROMPT_PATH,
            save_chunks=True,
            output_dir="audio_chunks",
            concat_filename="full_output.wav"
        )

        if device == "cuda":
            print(f"\n📊 GPU Memory used: {torch.cuda.memory_allocated() / 1e9:.2f} GB")

    except Exception as e:
        print(f"\n❌ Error occurred: {e}")
        print("💡 Make sure your environment has a compatible CUDA + PyTorch setup.")
        print("🔧 Install CUDA PyTorch with:")
        print("    pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121")

if __name__ == "__main__":
    main()
