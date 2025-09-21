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
import webbrowser
import subprocess
import platform
import pathlib
import pyautogui

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

class AdvancedVoiceAssistant:
    def __init__(self):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.audio_queue = queue.Queue(maxsize=10)
        self.is_playing = False
        self.should_stop = False
        self.generation_complete = False
        self.system_prompt = """You are a Voice AI assistant from Tech Dot Global...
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
        print("Initializing...")
        if self.device == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            torch.backends.cudnn.benchmark = True
            torch.cuda.set_per_process_memory_fraction(0.9)
        self.whisper_model = whisper.load_model("base").to(self.device)
        self.tts_model = ChatterboxTTS.from_pretrained(device=self.device)
        ollama.chat(model='phi3', messages=[
            {'role': 'system', 'content': self.system_prompt},
            {'role': 'user', 'content': 'Hello'}
        ])

    def handle_local_commands(self, text):
        command = text.lower()

        if "open browser" in command:
            webbrowser.open("https://www.google.com")
            return "Opening your browser."

        elif "open youtube" in command:
            webbrowser.open("https://www.youtube.com")
            return "Opening YouTube."

        elif "launch calculator" in command or "open calculator" in command:
            if platform.system() == "Windows":
                os.system("calc")
            elif platform.system() == "Darwin":
                os.system("open -a Calculator")
            else:
                subprocess.Popen(["gnome-calculator"])
            return "Launching calculator."

        elif "open notepad" in command:
            os.system("notepad" if platform.system() == "Windows" else "gedit")
            return "Opening Notepad."

        elif "take screenshot" in command:
            pyautogui.screenshot("screenshot.png")
            return "Screenshot saved."

        elif "open downloads" in command:
            downloads = str(pathlib.Path.home() / "Downloads")
            os.startfile(downloads) if platform.system() == "Windows" else subprocess.Popen(["xdg-open", downloads])
            return "Opening downloads folder."

        elif "mute system" in command:
            if platform.system() == "Windows":
                os.system("nircmd.exe mutesysvolume 1")  # Needs NirCmd tool
            return "Muting system."

        elif "lock screen" in command:
            if platform.system() == "Windows":
                os.system("rundll32.exe user32.dll,LockWorkStation")
            elif platform.system() == "Darwin":
                os.system("/System/Library/CoreServices/Menu\\ Extras/User.menu/Contents/Resources/CGSession -suspend")
            else:
                os.system("gnome-screensaver-command -l")
            return "Locking your screen."

        elif "play music" in command:
            webbrowser.open("https://open.spotify.com")
            return "Opening Spotify."

        elif "shutdown" in command:
            return "Sorry, I won't do that for safety reasons."

        return None  # No command matched`

    def get_voice_choice(self):
        voices = {
            "1": "Abdullah.wav",
            "2": "Alfred Pennyworth.wav",
            "3": "Benedict Cumberbatch.wav",
            "4": "Cillian Murphy.wav",
            "5": "Cristiano Ronaldo.wav",
            "6": "Default Speaker.wav",
            "7": "Dora the explorer.wav",
            "8": "Drake.wav",
            "9": "female.wav",
            "10": "Imran Khan.wav",
            "11": "Mahira Khan.wav",
            "12": "Mbappe.wav",
            "13": "Mo Salah.wav",
            "14": "Morgan Freeman.wav",
            "15": "Sir Micheal Cane.wav"
        }
        print("\nChoose a voice:")
        for key, value in voices.items():
            print(f"{key}. {value.replace('.wav', '')}")
        choice = input("\nEnter your choice number: ").strip()
        return f"voices/{voices[choice]}" if choice in voices else None

    def get_playback_mode(self):
        print("\nChoose audio playback mode:")
        print("1. Combined Audio (generate full audio in one go)")
        print("2. Chunked (Play in Real Time)")
        print("3. Chunked (Play at End)")
        choice = input("\nEnter your choice (1/2/3): ").strip()
        return choice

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

    def generate_combined_audio(self, text, audio_prompt_path):
        print(" Generating full audio in one go...")
        wav = self.tts_model.generate(text, audio_prompt_path=audio_prompt_path)
        wav = wav.cpu().numpy().squeeze()
        print(" Audio generated. Playing now...")
        sd.play(wav.astype('float32'), samplerate=self.tts_model.sr)
        sd.wait()

    def generate_and_play_chunked_at_end(self, text, audio_prompt_path):
        print(" Generating audio in chunks (will play at end)...")
        chunks = self.chunk_text(text)
        all_audio = []
        for i, chunk in enumerate(chunks):
            print(f"Generating chunk {i+1}/{len(chunks)}...")
            wav = self.tts_model.generate(chunk, audio_prompt_path=audio_prompt_path)
            all_audio.append(wav.cpu())
            if self.device == "cuda":
                torch.cuda.empty_cache()
                gc.collect()
        print(" All chunks generated. Playing full audio now...")
        final_audio = torch.cat(all_audio, dim=1).numpy().squeeze()
        sd.play(final_audio.astype('float32'), samplerate=self.tts_model.sr)
        sd.wait()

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
            wav = self.tts_model.generate(chunk, audio_prompt_path=audio_prompt_path)
            audio_np = wav.cpu().numpy().squeeze()
            self.audio_queue.put(audio_np)
            if self.device == "cuda":
                torch.cuda.empty_cache()
                gc.collect()
        self.generation_complete = True

    def generate_and_stream_audio(self, text, audio_prompt_path):
        chunks = self.chunk_text(text)
        print(f" Streaming {len(chunks)} chunks in real-time...")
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

    def get_ai_response(self, user_input):
        try:
            response = ollama.chat(model='phi3', messages=[
                {'role': 'system', 'content': self.system_prompt},
                {'role': 'user', 'content': user_input}
            ])
            return response['message']['content']
        except Exception as e:
            print(f"Ollama Error: {e}")
            return "I'm sorry, I couldn't process that right now."

    def record_audio(self, duration=5, sample_rate=16000):
        print(f" Recording for {duration}s...")
        audio = sd.rec(int(duration * sample_rate), samplerate=sample_rate, channels=1, dtype='float32')
        sd.wait()
        print(" Recording complete.")
        return audio

    def transcribe_audio(self, audio_data):
        temp_file = "temp.wav"
        ta.save(temp_file, torch.tensor(audio_data).T, 16000)
        result = self.whisper_model.transcribe(temp_file)
        os.remove(temp_file)
        print(f" Transcription: {result['text']}")
        return result["text"].strip()

    def run_interactive_loop(self):
        print("\n Tech Dot Global Voice Assistant")
        AUDIO_PROMPT_PATH = self.get_voice_choice()
        if not AUDIO_PROMPT_PATH:
            print("Invalid voice choice.")
            return

        playback_mode = self.get_playback_mode()

        try:
            while True:
                audio_data = self.record_audio()
                transcription = self.transcribe_audio(audio_data)
                if any(word in transcription.lower() for word in ['bye', 'quit', 'exit']):
                    print(" Goodbye.")
                    break
                local_response = self.handle_local_commands(transcription)
                if local_response:
                    print(f"Local Action: {local_response}")
                    self.generate_combined_audio(local_response, AUDIO_PROMPT_PATH)
                    continue

                ai_response = self.get_ai_response(transcription)
                print(f"LLM Response: {ai_response}")
                if playback_mode == "1":
                    self.generate_combined_audio(ai_response, AUDIO_PROMPT_PATH)
                elif playback_mode == "2":
                    self.generate_and_stream_audio(ai_response, AUDIO_PROMPT_PATH)
                elif playback_mode == "3":
                    self.generate_and_play_chunked_at_end(ai_response, AUDIO_PROMPT_PATH)
                else:
                    print("Invalid playback mode selected.")
        finally:
            self.should_stop = True
            self.audio_queue.put(None)
            if hasattr(self, 'player_thread'):
                self.player_thread.join(timeout=1)
            if self.device == "cuda":
                print(f"GPU memory used: {torch.cuda.memory_allocated() / 1e9:.2f} GB")

def main():
    try:
        assistant = AdvancedVoiceAssistant()
        assistant.run_interactive_loop()
    except Exception as e:
        print(f" Error: {e}")
        print(" Make sure to run `pip install openai-whisper ollama sounddevice`")

if __name__ == "__main__":
    main()