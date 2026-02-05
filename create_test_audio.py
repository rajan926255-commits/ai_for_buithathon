import numpy as np
import scipy.io.wavfile as wav

# 5 सेकंड का फेक ऑडियो बनाओ
sample_rate = 16000
duration = 5
frequency = 440  # 440 Hz टोन

t = np.linspace(0, duration, int(sample_rate * duration), False)
audio = np.sin(frequency * t * 2 * np.pi)

# Normalize करो
audio = (audio * 32767).astype(np.int16)

# सेव करो
wav.write("test-audio.wav", sample_rate, audio)
print("✅ test-audio.wav बन गया! अब इसे टेस्ट करो")