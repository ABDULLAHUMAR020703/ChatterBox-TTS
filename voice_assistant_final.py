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

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

class AdvancedVoiceAssistant:
    def __init__(self):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.audio_queue = queue.Queue(maxsize=10)
        self.is_playing = False
        self.should_stop = False
        self.generation_complete = False

        self.system_prompt = """You are a Voice AI assistant from Tech Dot Global. 
Your responses should be:
- Short and concise (1-2 sentences maximum)
- Professional but friendly
- Direct and to the point
- Helpful and informative
- In a conversational tone
- Respond in the same language as the user's input
- Add Tech Dot Global in the response sometimes

Always respond as if you're speaking through a voice interface. Keep responses brief and natural for speech synthesis."""

        self.init_models()

    def init_models(self):
        print("Initializing Advanced Voice Assistant...")
        print(f"Using device: {self.device}")

        if self.device == "cuda":
            print(f"GPU: {torch.cuda.get_device_name()}")
            print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
            self.optimize_for_speed()

        print("Loading Whisper model...")
        self.whisper_model = whisper.load_model("base").to(self.device)
        print("Whisper model loaded!")

        print("Loading ChatterboxTTS model...")
        self.tts_model = ChatterboxTTS.from_pretrained(device=self.device)
        print("TTS model loaded!")

        print("Testing Ollama connection...")
        try:
            response = ollama.chat(model='phi3', messages=[
                {'role': 'system', 'content': self.system_prompt},
                {'role': 'user', 'content': 'Hello'}
            ])
            print("Ollama Phi-3 connection successful!")
        except Exception as e:
            print(f"Ollama connection failed: {e}")
            raise e

    def optimize_for_speed(self):
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.set_per_process_memory_fraction(0.9)

    def record_audio(self, duration=5, sample_rate=16000):
        print(f"Recording for {duration} seconds... (speak now)")
        audio_data = sd.rec(int(duration * sample_rate), samplerate=sample_rate, channels=1, dtype='float32')
        sd.wait()
        print("✅ Recording complete!")
        return audio_data

    def transcribe_audio(self, audio_data):
        print("Transcribing audio...")
        temp_file = "temp_audio.wav"
        ta.save(temp_file, torch.tensor(audio_data).T, 16000)
        result = self.whisper_model.transcribe(temp_file)
        transcription = result["text"].strip()
        if os.path.exists(temp_file):
            os.remove(temp_file)
        print(f"Transcription: {transcription}")
        return transcription

    def get_voice_choice(self):
        voices = {
            "1": "Abdullah.wav", "2": "Alfred Pennyworth.wav", "3": "Benedict Cumberbatch.wav",
            "4": "Cillian Murphy.wav", "5": "Cristiano Ronaldo.wav", "6": "Default Speaker.wav",
            "7": "Dora the explorer.wav", "8": "Drake.wav", "9": "female.wav", "10": "Imran Khan.wav",
            "11": "Mahira Khan.wav", "12": "Mbappe.wav", "13": "Mo Salah.wav", "14": "Morgan Freeman.wav",
            "15": "Sir Micheal Cane.wav"
        }
        print("Choose a voice:")
        for key, value in voices.items():
            print(f"{key}. {value.replace('.wav', '')}")
        choice = input("\nEnter your choice number: ").strip()
        if choice in voices:
            selected_voice_path = f"voices/{voices[choice]}"
            print(f"\nYou selected: {voices[choice]}")
            print(f"Full path: {selected_voice_path}")
            return selected_voice_path

    def get_generation_mode(self):
        print("\nChoose audio generation mode:")
        print("1. Stream audio in chunks (real-time)")
        print("2. Generate full response first, then play")
        mode = input("Enter 1 or 2: ").strip()
        return "full" if mode == "2" else "chunked"

    def get_ai_response(self, user_input):
        print("Generating AI response...")
        try:
            response = ollama.chat(model='phi3', messages=[
                {'role': 'system', 'content': self.system_prompt},
                {'role': 'user', 'content': user_input}
            ])
            return response['message']['content']
        except Exception as e:
            print(f"Error getting AI response: {e}")
            return "I'm sorry, I couldn't generate a response right now."

    def chunk_text(self, text, max_words=6):
        sentences = re.split(r'(?<=[.!?]) +', text)
        chunks = []
        for sentence in sentences:
            words = sentence.split()
            for i in range(0, len(words), max_words):
                chunk = " ".join(words[i:i+max_words])
                if chunk.strip():
                    chunks.append(chunk)
        return chunks

    def audio_player_thread(self):
        with sd.OutputStream(samplerate=self.tts_model.sr, channels=1, dtype='float32') as stream:
            while not self.should_stop:
                try:
                    audio_data = self.audio_queue.get(timeout=0.1)
                    if audio_data is None:
                        break
                    self.is_playing = True
                    stream.write(audio_data.astype('float32'))
                    self.is_playing = False
                except queue.Empty:
                    continue
                except Exception as e:
                    print(f"Audio playback error: {e}")

    def audio_generator_thread(self, chunks, audio_prompt_path):
        for i, chunk in enumerate(chunks):
            if self.should_stop:
                break
            while self.audio_queue.qsize() >= 8 and not self.should_stop:
                time.sleep(0.1)
            if self.should_stop:
                break
            try:
                wav = self.tts_model.generate(chunk, audio_prompt_path=audio_prompt_path)
                wav = wav.cpu()
                audio_np = wav.numpy().squeeze()
                self.audio_queue.put(audio_np)
                if self.device == "cuda":
                    torch.cuda.empty_cache()
                    gc.collect()
            except Exception as e:
                print(f"Error generating chunk {i+1}: {e}")
        self.generation_complete = True

    def generate_and_stream_audio(self, text, audio_prompt_path=None):
        chunks = self.chunk_text(text)
        print(f"Streaming {len(chunks)} audio chunks with parallel processing...")
        self.generation_complete = False

        if not hasattr(self, 'player_thread') or not self.player_thread.is_alive():
            self.player_thread = threading.Thread(target=self.audio_player_thread)
            self.player_thread.daemon = True
            self.player_thread.start()

        generator_thread = threading.Thread(
            target=self.audio_generator_thread,
            args=(chunks, audio_prompt_path)
        )
        generator_thread.daemon = True
        generator_thread.start()

        while (not self.generation_complete or not self.audio_queue.empty()) and not self.should_stop:
            time.sleep(0.1)

    def generate_full_and_play(self, text, audio_prompt_path=None):
        chunks = self.chunk_text(text, max_words=50)
        print(f"Generating {len(chunks)} chunks first...")
        all_audio = []

        for i, chunk in enumerate(chunks):
            try:
                print(f"Generating chunk {i+1}: {chunk}")
                wav = self.tts_model.generate(chunk, audio_prompt_path=audio_prompt_path)
                wav = wav.cpu()
                audio_np = wav.numpy().squeeze()
                all_audio.append(audio_np)
                if self.device == "cuda":
                    torch.cuda.empty_cache()
                    gc.collect()
            except Exception as e:
                print(f"Error generating chunk {i+1}: {e}")

        if all_audio:
            final_audio = np.concatenate(all_audio)
            print("\n🔊 Playing full response...")
            sd.play(final_audio.astype("float32"), samplerate=self.tts_model.sr)
            sd.wait()

    def run_interactive_loop(self):
        print("\n Advanced Voice Assistant Ready!")
        print(" Say 'bye' or 'quit' to exit")
        print(" Features: Real-time streaming with parallel audio generation")
        print(" AI: Tech Dot Global Voice Assistant - Short, concise responses")
        print("=" * 60)

        AUDIO_PROMPT_PATH = self.get_voice_choice()
        if not AUDIO_PROMPT_PATH:
            return

        generation_mode = self.get_generation_mode()

        try:
            while True:
                audio_data = self.record_audio(duration=5)
                transcription = self.transcribe_audio(audio_data)

                if not transcription:
                    print(" No speech detected, please try again.")
                    continue

                if any(word in transcription.lower() for word in ['bye', 'quit', 'exit', 'stop']):
                    print(" Goodbye! Exiting...")
                    break

                ai_response = self.get_ai_response(transcription)

                if generation_mode == "full":
                    self.generate_full_and_play(ai_response, audio_prompt_path=AUDIO_PROMPT_PATH)
                else:
                    self.generate_and_stream_audio(ai_response, audio_prompt_path=AUDIO_PROMPT_PATH)

                print("\n" + "="*60)

        except KeyboardInterrupt:
            print("\nInterrupted by user. Exiting...")
        finally:
            self.should_stop = True
            self.audio_queue.put(None)
            if hasattr(self, 'player_thread'):
                self.player_thread.join(timeout=1)
            if self.device == "cuda":
                print(f" Final GPU Memory used: {torch.cuda.memory_allocated() / 1e9:.2f} GB")

def main():
    try:
        assistant = AdvancedVoiceAssistant()
        assistant.run_interactive_loop()
    except Exception as e:
        print(f" Error: {e}")
        print(" Make sure all dependencies are installed:")
        print(" pip install openai-whisper ollama sounddevice")

if __name__ == "__main__":
    main()
