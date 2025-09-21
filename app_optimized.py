import torchaudio as ta
from chatterbox.tts import ChatterboxTTS
import torch
import warnings
import time
from transformers import AutoTokenizer
import gc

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

def generate_audio_optimized(model, text, audio_prompt_path=None, filename="output.wav"):
    """Generate audio with optimizations"""
    start_time = time.time()
    
    try:
        # Generate audio
        if audio_prompt_path:
            wav = model.generate(text, audio_prompt_path=audio_prompt_path)
        else:
            wav = model.generate(text)
        
        # Save audio
        ta.save(filename, wav, model.sr)
        
        end_time = time.time()
        duration = end_time - start_time
        
        print(f"✅ Generated {filename} in {duration:.2f} seconds")
        return wav, duration
        
    except Exception as e:
        print(f"❌ Error generating {filename}: {e}")
        return None, 0

def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"🚀 Using device: {device}")
    
    if device == "cuda":
        print(f"🎮 GPU: {torch.cuda.get_device_name()}")
        print(f"💾 GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
        optimize_for_speed()
    
    try:
        print("📥 Loading ChatterboxTTS model...")
        model = ChatterboxTTS.from_pretrained(device=device)
        print("✅ Model loaded successfully!")
        
        if device == "cuda" and hasattr(torch, "compile"):
            try:
                model = torch.compile(model)
                print("🧠 Compiled model with torch.compile()")
            except Exception as e:
                print(f"⚠️ Failed to compile model: {e}")
        
        text = ("Hello my name is Imran Khan and I am a Voice of AI from the Company Tech Dot Global "
                "and I am here to help you with your questions and concerns")
        
        print(f"\n🎤 Generating audio for text: {text[:50]}...")
        
        AUDIO_PROMPT_PATH = "voices/Cristiano Ronaldo.wav"
        wav2, duration2 = generate_audio_optimized(model, text, audio_prompt_path=AUDIO_PROMPT_PATH, filename="test-2-optimized.wav")
        
        print(f"\n📊 Performance Summary:")
        print(f"   Custom voice: {duration2:.2f}s")
        
        if device == "cuda":
            print(f"   GPU Memory used: {torch.cuda.memory_allocated() / 1e9:.2f} GB")
        
        # Post-generation cleanup (if needed)
        if device == "cuda":
            torch.cuda.empty_cache()
            gc.collect()
        
    except Exception as e:
        print(f"❌ Error occurred: {e}")
        print("💡 If you're getting CUDA errors, make sure you have a CUDA-compatible PyTorch installation")
        print("🔧 You can install CUDA PyTorch with: pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121")

if __name__ == "__main__":
    main() 