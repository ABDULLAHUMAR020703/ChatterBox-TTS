import torchaudio as ta
from chatterbox.tts import ChatterboxTTS
import torch
import warnings
import time
import sounddevice as sd
import re
import gc
import os
import whisper
import ollama
import threading
import queue
import numpy as np
from typing import List

# Suppress warnings for cleaner output
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

class ConfigurableVoiceAssistant:
    def __init__(self, config=None):
        # Default configuration
        self.config = {
            # Audio recording settings
            'recording_duration': 5,      # Seconds to record (adjust this!)
            'sample_rate': 16000,         # Audio sample rate
            
            # Text chunking settings
            'max_words_per_chunk': 6,     # Words per audio chunk (adjust this!)
            'min_chunk_length': 3,        # Minimum words per chunk
            
            # Audio processing settings
            'audio_queue_size': 10,       # Max audio chunks in queue
            'queue_threshold': 8,         # When to pause generation
            
            # Performance settings
            'gpu_memory_fraction': 0.9,   # GPU memory usage
            'clear_memory_between_chunks': True,
            
            # Voice settings
            'audio_prompt_path': "Imran_Khan.wav",
            
            # Exit commands
            'exit_commands': ['bye', 'quit', 'exit', 'stop']
        }
        
        # Update with custom config if provided
        if config:
            self.config.update(config)
        
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.audio_queue = queue.Queue(maxsize=self.config['audio_queue_size'])
        self.is_playing = False
        self.should_stop = False
        self.generation_complete = False
        
        # Initialize models
        self.init_models()
        
    def init_models(self):
        """Initialize all models (Whisper, TTS, Ollama)"""
        print("🚀 Initializing Configurable Voice Assistant...")
        print(f"🎮 Using device: {self.device}")
        print(f"⚙️ Configuration:")
        print(f"   📝 Recording duration: {self.config['recording_duration']}s")
        print(f"   🎵 Words per chunk: {self.config['max_words_per_chunk']}")
        print(f"   🎯 Queue size: {self.config['audio_queue_size']}")
        
        if self.device == "cuda":
            print(f"🎮 GPU: {torch.cuda.get_device_name()}")
            print(f"💾 GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
            self.optimize_for_speed()
        
        # Load Whisper model
        print("📥 Loading Whisper model...")
        self.whisper_model = whisper.load_model("base").to(self.device)
        print("✅ Whisper model loaded!")
        
        # Load TTS model
        print("📥 Loading ChatterboxTTS model...")
        self.tts_model = ChatterboxTTS.from_pretrained(device=self.device)
        print("✅ TTS model loaded!")
        
        # Test Ollama connection
        print("📥 Testing Ollama connection...")
        try:
            response = ollama.chat(model='phi3', messages=[{'role': 'user', 'content': 'Hello'}])
            print("✅ Ollama Phi-3 connection successful!")
        except Exception as e:
            print(f"❌ Ollama connection failed: {e}")
            print("💡 Make sure Ollama is running and phi3 model is installed")
            print("🔧 Install with: ollama pull phi3")
            raise e
    
    def optimize_for_speed(self):
        """Apply various optimizations for faster inference"""
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
        
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.set_per_process_memory_fraction(self.config['gpu_memory_fraction'])
    
    def record_audio(self, duration=None, sample_rate=None):
        """Record audio from microphone with configurable duration"""
        if duration is None:
            duration = self.config['recording_duration']
        if sample_rate is None:
            sample_rate = self.config['sample_rate']
            
        print(f"🎤 Recording for {duration} seconds... (speak now)")
        
        # Record audio
        audio_data = sd.rec(int(duration * sample_rate), 
                          samplerate=sample_rate, 
                          channels=1, 
                          dtype='float32')
        sd.wait()
        
        print("✅ Recording complete!")
        return audio_data
    
    def transcribe_audio(self, audio_data):
        """Transcribe audio using Whisper"""
        print("🔍 Transcribing audio...")
        
        # Save audio temporarily
        temp_file = "temp_audio.wav"
        ta.save(temp_file, torch.tensor(audio_data).T, self.config['sample_rate'])
        
        # Transcribe
        result = self.whisper_model.transcribe(temp_file)
        transcription = result["text"].strip()
        
        # Clean up
        if os.path.exists(temp_file):
            os.remove(temp_file)
        
        print(f"📝 Transcription: {transcription}")
        return transcription
    
    def get_ai_response(self, user_input):
        """Get response from Ollama Phi-3"""
        print("🤖 Generating AI response...")
        
        try:
            response = ollama.chat(model='phi3', messages=[
                {'role': 'user', 'content': user_input}
            ])
            ai_response = response['message']['content']
            print(f"🤖 AI Response: {ai_response}")
            return ai_response
        except Exception as e:
            print(f"❌ Error getting AI response: {e}")
            return "I'm sorry, I couldn't generate a response right now."
    
    def chunk_text(self, text, max_words=None):
        """Split text into smaller chunks with configurable size"""
        if max_words is None:
            max_words = self.config['max_words_per_chunk']
            
        sentences = re.split(r'(?<=[.!?]) +', text)
        chunks = []
        for sentence in sentences:
            words = sentence.split()
            for i in range(0, len(words), max_words):
                chunk = " ".join(words[i:i+max_words])
                if chunk.strip() and len(chunk.split()) >= self.config['min_chunk_length']:
                    chunks.append(chunk)
        return chunks
    
    def audio_player_thread(self):
        """Background thread for playing audio"""
        with sd.OutputStream(samplerate=self.tts_model.sr, channels=1, dtype='float32') as stream:
            while not self.should_stop:
                try:
                    audio_data = self.audio_queue.get(timeout=0.1)
                    if audio_data is None:  # Stop signal
                        break
                    
                    self.is_playing = True
                    stream.write(audio_data.astype('float32'))
                    self.is_playing = False
                    
                except queue.Empty:
                    continue
                except Exception as e:
                    print(f"❌ Audio playback error: {e}")
    
    def audio_generator_thread(self, chunks, audio_prompt_path):
        """Background thread for generating audio"""
        for i, chunk in enumerate(chunks):
            if self.should_stop:
                break
                
            try:
                # Wait if queue is full (audio is playing faster than we can generate)
                while self.audio_queue.qsize() >= self.config['queue_threshold'] and not self.should_stop:
                    time.sleep(0.1)
                
                if self.should_stop:
                    break
                
                # Generate audio for this chunk
                wav = self.tts_model.generate(chunk, audio_prompt_path=audio_prompt_path)
                wav = wav.cpu()
                audio_np = wav.numpy().squeeze()
                
                # Add to audio queue for playback
                self.audio_queue.put(audio_np)
                
                # Clear GPU memory if enabled
                if self.config['clear_memory_between_chunks'] and self.device == "cuda":
                    torch.cuda.empty_cache()
                    gc.collect()
                    
            except Exception as e:
                print(f"❌ Error generating chunk {i+1}: {e}")
        
        self.generation_complete = True
    
    def generate_and_stream_audio(self, text, audio_prompt_path=None):
        """Generate and stream audio with configurable settings"""
        if audio_prompt_path is None:
            audio_prompt_path = self.config['audio_prompt_path']
            
        chunks = self.chunk_text(text)
        print(f"🎵 Streaming {len(chunks)} audio chunks (max {self.config['max_words_per_chunk']} words each)...")
        
        # Reset flags
        self.generation_complete = False
        
        # Start audio player thread if not already running
        if not hasattr(self, 'player_thread') or not self.player_thread.is_alive():
            self.player_thread = threading.Thread(target=self.audio_player_thread)
            self.player_thread.daemon = True
            self.player_thread.start()
        
        # Start audio generator thread
        generator_thread = threading.Thread(
            target=self.audio_generator_thread, 
            args=(chunks, audio_prompt_path)
        )
        generator_thread.daemon = True
        generator_thread.start()
        
        # Wait for both generation and playback to complete
        while (not self.generation_complete or not self.audio_queue.empty()) and not self.should_stop:
            time.sleep(0.1)
    
    def run_interactive_loop(self):
        """Main interactive loop with configurable settings"""
        print(f"\n🎤 Configurable Voice Assistant Ready!")
        print(f"💬 Say any of {self.config['exit_commands']} to exit")
        print(f"⚙️ Current settings:")
        print(f"   🎤 Recording: {self.config['recording_duration']}s")
        print(f"   🎵 Chunk size: {self.config['max_words_per_chunk']} words")
        print(f"   🎯 Queue limit: {self.config['audio_queue_size']} chunks")
        print("=" * 60)
        
        try:
            while True:
                # Record user input with configurable duration
                audio_data = self.record_audio()
                
                # Transcribe
                transcription = self.transcribe_audio(audio_data)
                
                if not transcription:
                    print("🔇 No speech detected, please try again.")
                    continue
                
                # Check for exit commands
                if any(word in transcription.lower() for word in self.config['exit_commands']):
                    print("👋 Goodbye! Exiting...")
                    break
                
                # Get AI response
                ai_response = self.get_ai_response(transcription)
                
                # Generate and stream audio response
                self.generate_and_stream_audio(ai_response)
                
                print("\n" + "="*60)
                
        except KeyboardInterrupt:
            print("\n👋 Interrupted by user. Exiting...")
        finally:
            self.should_stop = True
            # Send stop signal to audio player
            self.audio_queue.put(None)
            if hasattr(self, 'player_thread'):
                self.player_thread.join(timeout=1)
            
            if self.device == "cuda":
                print(f"📊 Final GPU Memory used: {torch.cuda.memory_allocated() / 1e9:.2f} GB")

def main():
    # Example configurations - choose one or create your own!
    
    # Configuration 1: Fast and responsive (small chunks, short recording)
    fast_config = {
        'recording_duration': 3,      # 3 seconds recording
        'max_words_per_chunk': 4,     # 4 words per chunk
        'audio_queue_size': 8,        # Smaller queue
    }
    
    # Configuration 2: Balanced (medium chunks, medium recording)
    balanced_config = {
        'recording_duration': 5,      # 5 seconds recording
        'max_words_per_chunk': 6,     # 6 words per chunk
        'audio_queue_size': 10,       # Medium queue
    }
    
    # Configuration 3: Quality focused (larger chunks, longer recording)
    quality_config = {
        'recording_duration': 8,      # 8 seconds recording
        'max_words_per_chunk': 10,    # 10 words per chunk
        'audio_queue_size': 12,       # Larger queue
    }
    
    # Configuration 4: Ultra-fast (tiny chunks, very short recording)
    ultra_fast_config = {
        'recording_duration': 2,      # 2 seconds recording
        'max_words_per_chunk': 3,     # 3 words per chunk
        'audio_queue_size': 6,        # Small queue
    }
    
    print("🎛️ Choose your configuration:")
    print("1. Fast and responsive (3s recording, 4 words/chunk)")
    print("2. Balanced (5s recording, 6 words/chunk) - RECOMMENDED")
    print("3. Quality focused (8s recording, 10 words/chunk)")
    print("4. Ultra-fast (2s recording, 3 words/chunk)")
    print("5. Custom configuration")
    
    choice = input("Enter your choice (1-5): ").strip()
    
    if choice == "1":
        config = fast_config
        print("🚀 Using fast configuration...")
    elif choice == "2":
        config = balanced_config
        print("⚖️ Using balanced configuration...")
    elif choice == "3":
        config = quality_config
        print("🎯 Using quality configuration...")
    elif choice == "4":
        config = ultra_fast_config
        print("⚡ Using ultra-fast configuration...")
    elif choice == "5":
        # Custom configuration
        print("\n🎛️ Custom Configuration:")
        recording_duration = float(input("Recording duration (seconds): ") or "5")
        max_words = int(input("Words per chunk: ") or "6")
        queue_size = int(input("Audio queue size: ") or "10")
        
        config = {
            'recording_duration': recording_duration,
            'max_words_per_chunk': max_words,
            'audio_queue_size': queue_size,
        }
        print("🔧 Using custom configuration...")
    else:
        print("❌ Invalid choice, using balanced configuration...")
        config = balanced_config
    
    try:
        assistant = ConfigurableVoiceAssistant(config)
        assistant.run_interactive_loop()
    except Exception as e:
        print(f"❌ Error: {e}")
        print("💡 Make sure all dependencies are installed:")
        print("   pip install openai-whisper ollama sounddevice")

if __name__ == "__main__":
    main() 