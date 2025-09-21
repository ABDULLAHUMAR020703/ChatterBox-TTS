# 🎤 Interactive Voice Assistant with CUDA Acceleration

A complete voice assistant system that uses your microphone, transcribes speech with Whisper, generates responses with Ollama Phi-3, and synthesizes speech with ChatterboxTTS - all running on CUDA for maximum performance.

## 🚀 Features

### ✅ **Complete Voice Pipeline**
- **🎤 Microphone Input**: Real-time audio recording
- **🔍 Speech Recognition**: Whisper CUDA-enabled transcription
- **🤖 AI Responses**: Ollama Phi-3 with custom Tech Dot Global prompts
- **🎵 Speech Synthesis**: ChatterboxTTS with custom voice cloning
- **🔊 Real-time Playback**: Streaming audio output

### ✅ **Advanced Optimizations**
- **⚡ CUDA Acceleration**: All models run on GPU
- **🔄 Parallel Processing**: Audio generation while playing previous chunks
- **💾 Memory Management**: Efficient GPU memory usage
- **🎯 Streaming**: Real-time audio generation and playback

### ✅ **Interactive Features**
- **🔄 Continuous Loop**: Keep talking until you say "bye" or "quit"
- **🎙️ Voice Cloning**: Uses your custom voice prompt (Imran_Khan.wav)
- **📝 Text Display**: Shows transcription and AI responses
- **⏱️ Performance Monitoring**: Real-time speed and memory tracking
- **🤖 Custom AI Personality**: Tech Dot Global Voice Assistant with short, concise responses

## 📁 Files Overview

| File | Purpose | Features |
|------|---------|----------|
| `voice_assistant_final.py` | **Main Assistant** | Complete interactive voice assistant with custom prompts |
| `voice_assistant_configurable.py` | **Configurable Version** | Interactive configuration with preset options |
| `chunked.py` | **Chunked TTS** | Text-to-speech with chunked processing |
| `app_optimized.py` | **Optimized TTS** | Single audio generation with optimizations |
| `CONFIGURATION_GUIDE.md` | **Configuration Guide** | Complete guide for tweaking settings |

## 🛠️ Installation

### Prerequisites
- NVIDIA GPU with CUDA support
- Python 3.8+
- Windows 10/11

### Setup
```bash
# 1. Create virtual environment
python -m venv venv
.\venv\Scripts\Activate.ps1

# 2. Install dependencies
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
pip install chatterbox-tts openai-whisper ollama sounddevice

# 3. Install Ollama and Phi-3 model
# Download Ollama from https://ollama.ai
ollama pull phi3
```

## 🎯 Usage

### Main Voice Assistant (Recommended)
```bash
python voice_assistant_final.py
```

**Features:**
- Custom Tech Dot Global AI personality
- Short, concise responses (1-2 sentences)
- Professional but friendly tone
- Optimized for voice interface

**How it works:**
1. **🎤 Record**: Speak for 5 seconds when prompted
2. **🔍 Transcribe**: Whisper converts speech to text
3. **🤖 Generate**: Phi-3 creates short AI response
4. **🎵 Synthesize**: ChatterboxTTS generates audio with your voice
5. **🔊 Play**: Audio streams in real-time with parallel processing
6. **🔄 Repeat**: Continue until you say "bye" or "quit"

### Configurable Version
```bash
python voice_assistant_configurable.py
```

Choose from preset configurations or create your own custom settings.

### Other Scripts
```bash
# Chunked TTS processing
python chunked.py

# Optimized single generation
python app_optimized.py
```

## ⚡ Performance

### Hardware Used
- **GPU**: NVIDIA GeForce RTX 4060 Laptop GPU (8.6 GB)
- **CUDA**: PyTorch 2.5.1+cu121
- **Memory**: 3.5-3.8 GB GPU memory usage

### Speed Metrics
- **Whisper**: ~1-2 seconds for transcription
- **Phi-3**: ~2-5 seconds for response generation
- **TTS**: ~20-25 iterations/second on GPU
- **Audio Generation**: ~2-4 seconds per chunk
- **Parallel Processing**: Audio plays while next chunk generates

## 🎵 Voice Customization

### Using Your Voice
1. Record a clear audio sample of your voice (10-30 seconds)
2. Save as `Imran_Khan.wav` in the project directory
3. The assistant will use this for voice cloning

### Voice Quality Tips
- **Clear Audio**: Use good microphone, minimal background noise
- **Consistent Speech**: Speak naturally, avoid shouting or whispering
- **Length**: 10-30 seconds provides good voice cloning
- **Format**: WAV format, 16kHz or higher sample rate

## 🤖 AI Personality

The voice assistant uses a custom system prompt that makes it:
- **Short and concise** (1-2 sentences maximum)
- **Professional but friendly**
- **Direct and to the point**
- **Helpful and informative**
- **Conversational tone**

Perfect for voice interface interactions!

## 🔧 Troubleshooting

### Common Issues

**CUDA Not Available**
```bash
# Check CUDA installation
python -c "import torch; print(torch.cuda.is_available())"

# Reinstall CUDA PyTorch
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
```

**Ollama Connection Failed**
```bash
# Check if Ollama is running
ollama list

# Install Phi-3 model
ollama pull phi3
```

**Audio Recording Issues**
```bash
# Check audio devices
python -c "import sounddevice as sd; print(sd.query_devices())"
```

### Performance Optimization
- **GPU Memory**: Close other GPU applications
- **Chunk Size**: Adjust `max_words` in chunk_text() for different speeds
- **Model Size**: Use smaller Whisper models for faster transcription

## 🎉 Key Features Summary

✅ **Fully CUDA-enabled** - All models run on GPU  
✅ **Real-time streaming** - Audio plays while generating next chunk  
✅ **Voice cloning** - Uses your custom voice prompt  
✅ **Interactive loop** - Continuous conversation until exit  
✅ **Memory optimized** - Efficient GPU memory management  
✅ **Parallel processing** - Audio generation and playback overlap  
✅ **Error handling** - Robust error recovery and user feedback  
✅ **Custom AI personality** - Tech Dot Global Voice Assistant  
✅ **Short responses** - Optimized for voice interface  

## 🚀 Advanced Features

### Parallel Processing Architecture
- **Audio Player Thread**: Handles audio playback
- **Audio Generator Thread**: Generates TTS audio
- **Queue Management**: Coordinates between threads
- **Memory Management**: GPU memory cleanup between chunks

### Streaming Optimization
- **Chunked Processing**: Breaks text into manageable pieces
- **Queue Buffering**: Prevents audio gaps
- **Real-time Generation**: No waiting for complete audio
- **Memory Efficiency**: Processes chunks sequentially

### Custom AI Prompts
- **System Prompt**: Defines AI personality and response style
- **Short Responses**: Optimized for voice synthesis
- **Professional Tone**: Tech Dot Global branding
- **Conversational**: Natural speech patterns

This voice assistant provides a complete, production-ready solution for interactive voice AI with local models, CUDA acceleration, and custom AI personality! 🎤✨ 