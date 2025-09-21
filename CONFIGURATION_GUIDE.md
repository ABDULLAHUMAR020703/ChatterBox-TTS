# 🎛️ Configuration Guide: Tweak Chunk Size & Recording Time

## 🎯 **Quick Configuration Options**

### **Option 1: Use the Interactive Configurator**
```bash
python voice_assistant_configurable.py
```
This will let you choose from preset configurations or create your own!

### **Option 2: Direct Code Modification**
Edit the configuration in any of the voice assistant files:

## 📝 **Key Parameters to Tweak**

### **1. Recording Duration** 🎤
```python
'recording_duration': 5,  # Seconds to record
```

**Recommended Values:**
- **2-3 seconds**: Fast, responsive, good for short commands
- **5 seconds**: Balanced, good for most conversations
- **8-10 seconds**: Longer, better for complex questions

### **2. Chunk Size (Words per Audio Chunk)** 🎵
```python
'max_words_per_chunk': 6,  # Words per audio chunk
```

**Recommended Values:**
- **3-4 words**: Ultra-fast streaming, more natural flow
- **6-8 words**: Balanced performance and quality
- **10-12 words**: Better audio quality, slightly slower

### **3. Audio Queue Size** 🎯
```python
'audio_queue_size': 10,  # Max audio chunks in queue
```

**Recommended Values:**
- **6-8**: Fast response, less memory usage
- **10-12**: Balanced performance
- **15-20**: Smoother playback, more memory usage

## ⚡ **Performance vs Quality Trade-offs**

### **🚀 Speed-Optimized Configuration**
```python
config = {
    'recording_duration': 2,      # Very short recording
    'max_words_per_chunk': 3,     # Tiny chunks
    'audio_queue_size': 6,        # Small queue
}
```
**Pros:** Fastest response, real-time feel
**Cons:** More frequent interruptions, lower audio quality

### **⚖️ Balanced Configuration (Recommended)**
```python
config = {
    'recording_duration': 5,      # Medium recording
    'max_words_per_chunk': 6,     # Medium chunks
    'audio_queue_size': 10,       # Medium queue
}
```
**Pros:** Good balance of speed and quality
**Cons:** Moderate resource usage

### **🎯 Quality-Optimized Configuration**
```python
config = {
    'recording_duration': 8,      # Longer recording
    'max_words_per_chunk': 10,    # Larger chunks
    'audio_queue_size': 12,       # Larger queue
}
```
**Pros:** Best audio quality, smoother playback
**Cons:** Slower response, more memory usage

## 🔧 **How to Modify Existing Files**

### **For `voice_assistant_final.py`:**
Find this section and modify:
```python
def chunk_text(self, text, max_words=6):  # Change 6 to your desired value
    """Split text into smaller chunks for streaming"""
```

And in the main loop:
```python
audio_data = self.record_audio(duration=5)  # Change 5 to your desired seconds
```

### **For `voice_assistant_simple.py`:**
Same modifications as above.

### **For `chunked.py`:**
```python
def chunk_text(text, max_words=15):  # Change 15 to your desired value
```

## 📊 **Performance Impact Guide**

| Setting | Speed Impact | Quality Impact | Memory Usage |
|---------|-------------|----------------|--------------|
| **Recording Duration** | ⬇️ Longer = Slower | ⬆️ Longer = Better | No change |
| **Chunk Size** | ⬇️ Smaller = Faster | ⬇️ Smaller = Lower | ⬇️ Smaller = Less |
| **Queue Size** | ⬆️ Larger = Smoother | No change | ⬆️ Larger = More |

## 🎛️ **Advanced Configuration Options**

### **Custom Configuration Example:**
```python
custom_config = {
    # Audio recording settings
    'recording_duration': 4,      # 4 seconds
    'sample_rate': 16000,         # Audio quality
    
    # Text chunking settings
    'max_words_per_chunk': 5,     # 5 words per chunk
    'min_chunk_length': 2,        # Minimum 2 words
    
    # Audio processing settings
    'audio_queue_size': 8,        # 8 chunks in queue
    'queue_threshold': 6,         # Pause at 6 chunks
    
    # Performance settings
    'gpu_memory_fraction': 0.85,  # Use 85% GPU memory
    'clear_memory_between_chunks': True,
    
    # Voice settings
    'audio_prompt_path': "Imran_Khan.wav",
    
    # Exit commands
    'exit_commands': ['bye', 'quit', 'exit', 'stop', 'end']
}

assistant = ConfigurableVoiceAssistant(custom_config)
```

## 🎯 **Recommended Configurations by Use Case**

### **🎮 Gaming/Real-time Applications**
```python
gaming_config = {
    'recording_duration': 2,
    'max_words_per_chunk': 3,
    'audio_queue_size': 6,
}
```

### **💼 Professional/Meeting Use**
```python
professional_config = {
    'recording_duration': 6,
    'max_words_per_chunk': 8,
    'audio_queue_size': 12,
}
```

### **🎵 Content Creation/Audio Quality**
```python
content_config = {
    'recording_duration': 10,
    'max_words_per_chunk': 12,
    'audio_queue_size': 15,
}
```

### **📱 Mobile/Low Resource**
```python
mobile_config = {
    'recording_duration': 3,
    'max_words_per_chunk': 4,
    'audio_queue_size': 5,
    'gpu_memory_fraction': 0.7,
}
```

## 🔍 **Testing Different Configurations**

1. **Start with balanced settings** (5s recording, 6 words/chunk)
2. **Test recording duration** by trying 3s, 5s, 8s
3. **Test chunk size** by trying 4, 6, 8, 10 words
4. **Monitor performance** and adjust accordingly

## 💡 **Pro Tips**

- **Smaller chunks** = More natural streaming but more processing overhead
- **Larger chunks** = Better audio quality but less responsive
- **Shorter recording** = Faster interaction but may cut off speech
- **Longer recording** = More complete thoughts but slower response
- **Monitor GPU memory** - if you see OOM errors, reduce queue size

## 🚀 **Quick Start Commands**

```bash
# Use interactive configurator
python voice_assistant_configurable.py

# Or modify existing files directly
# Edit the values in voice_assistant_final.py and run:
python voice_assistant_final.py
```

This guide gives you complete control over the performance and behavior of your voice assistant! 🎛️✨ 