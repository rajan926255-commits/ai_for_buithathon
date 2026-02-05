import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
import os

print("🤖 Demo मॉडेल ट्रेन हो रहा है...")

# ===== असली डेटा के लिए ये बदलो =====
# AI_samples/ फोल्डर में AI आवाज़ें रखो (label=1)
# Human_samples/ फोल्डर में इंसानी आवाज़ें रखो (label=0)

def extract_features(audio, sr):
    """MFCC फीचर्स निकालो"""
    import librosa
    mfccs = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=13)
    return np.mean(mfccs, axis=1)

def collect_features_from_folder(folder_path):
    """फोल्डर से सभी ऑडियो की फीचर्स निकालो"""
    features = []
    if not os.path.exists(folder_path):
        return features
        
    for file in os.listdir(folder_path):
        if file.endswith(('.wav', '.mp3')):
            try:
                audio, sr = librosa.load(os.path.join(folder_path, file), sr=16000)
                features.append(extract_features(audio, sr))
            except:
                continue
    return features

# ===== असली डेटा इकट्ठा करो (अभी के लिए डेमो) =====
X_train = []
y_train = []

# डेमो: AI samples (अभी random, बाद में बदलो)
print("AI samples प्रोसेस हो रहे हैं...")
ai_features = collect_features_from_folder("AI_samples/")
if ai_features:
    X_train.extend(ai_features)
    y_train.extend([1] * len(ai_features))

# डेमो: Human samples
print("Human samples प्रोसेस हो रहे हैं...")
human_features = collect_features_from_folder("Human_samples/")
if human_features:
    X_train.extend(human_features)
    y_train.extend([0] * len(human_features))

# अगर कोई रियल डेटा नहीं है तो डेमो डेटा यूज़ करो
if len(X_train) < 10:
    print("⚠️ रियल डेटा नहीं मिला! डेमो डेटा यूज़ कर रहा हूं...")
    X_train = np.random.rand(100, 13)
    y_train = np.random.randint(0, 2, 100)

# मॉडेल ट्रेन करो
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# सेव करो
joblib.dump(model, 'voice_detector.pkl')
print(f"✅ मॉडेल सेव हो गया! सैंपल्स: {len(X_train)}")
print(f"✅ फाइल बन गई: voice_detector.pkl (इसे डिप्लॉयमेंट पर भी भेजो)")