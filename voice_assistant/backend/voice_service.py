import os
import subprocess
import time
from faster_whisper import WhisperModel
import wave

# Configuration
# Assuming runs from voice_assistant/
PIPER_BINARY = "./venv/bin/piper"
PIPER_MODEL = "./models/en_US-lessac-medium.onnx"
WHISPER_MODEL_SIZE = "tiny.en" # Optimized for speed on CPU

class VoiceService:
    def __init__(self):
        print("Initializing Voice Service...")
        # Initialize STT
        print(f"Loading Whisper model: {WHISPER_MODEL_SIZE}...")
        self.stt_model = WhisperModel(WHISPER_MODEL_SIZE, device="cpu", compute_type="int8")
        
        # Verify TTS paths
        if not os.path.exists(PIPER_BINARY):
            print(f"WARNING: Piper binary not found at {PIPER_BINARY}")
        if not os.path.exists(PIPER_MODEL):
            print(f"WARNING: Piper model not found at {PIPER_MODEL}")
            
        print("Voice Service Initialized.")

    def transcribe(self, audio_file_path):
        """
        Transcribe audio file to text.
        audio_file_path: path to wav file (16khz preferred)
        """
        start_time = time.time()
        segments, info = self.stt_model.transcribe(audio_file_path, beam_size=5)
        text = " ".join([segment.text for segment in segments])
        print(f"STT Duration: {time.time() - start_time:.4f}s")
        return text.strip()

    def text_to_speech(self, text, output_file="response.wav"):
        """
        Convert text to audio using Piper.
        """
        start_time = time.time()
        
        # Piper expects text via stdin
        cmd = [
            PIPER_BINARY,
            "--model", PIPER_MODEL,
            "--output_file", output_file
        ]
        
        process = subprocess.Popen(
            cmd, 
            stdin=subprocess.PIPE, 
            stdout=subprocess.PIPE, 
            stderr=subprocess.PIPE
        )
        
        stdout, stderr = process.communicate(input=text.encode("utf-8"))
        
        if process.returncode != 0:
            print(f"TTS Error: {stderr.decode()}")
            raise Exception("Piper TTS failed")
            
        print(f"TTS Duration: {time.time() - start_time:.4f}s")
        return output_file

if __name__ == "__main__":
    # Test
    voice = VoiceService()
    
    # Test TTS
    print("Testing TTS...")
    voice.text_to_speech("Hello, I am your support assistant. How can I help you?", "test_tts.wav")
    print("Generated test_tts.wav")
    
    # Test STT (using the generated file)
    # Note: Piper generates 22050Hz usually? Whisper handles resampling but works best with 16kHz.
    # We'll see if whisper accepts it directly.
    print("Testing STT...")
    text = voice.transcribe("test_tts.wav")
    print(f"Transcribed: {text}")
