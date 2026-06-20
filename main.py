from fastapi import FastAPI, File, UploadFile, HTTPException, Header
from fastapi.responses import JSONResponse, FileResponse
import librosa
import numpy as np
import joblib
import time
from typing import Optional
import io

app = FastAPI(title="AI Voice Detector")

# API KEY (अपना यूनीक बनाओ)
API_KEY = "hackathon_2026_yourname_12345"

# मॉडेल लोड करो
try:
    MODEL = joblib.load('voice_detector.pkl')
    print("✅ मॉडेल लोड हो गया!")
except Exception as e:
    print(f"❌ मॉडेल लोड नहीं हुआ: {e}")
    MODEL = None

@app.post("/detect-voice")
async def detect_voice(
    audio: UploadFile = File(...),
    x_api_key: Optional[str] = Header(None)
):
    start_time = time.time()
    
    # ===== 1. API Key वैलिडेशन =====
    if x_api_key != API_KEY:
        raise HTTPException(status_code=401, detail="गलत API Key")
    
    # ===== 2. फाइल वैलिडेशन (ढीला कर दिया) =====
    print(f"📥 फाइल मिली: {audio.filename}, टाइप: {audio.content_type}")
    
    # सिर्फ फाइलनेम से भी चेक करो (बैकअप)
    allowed_extensions = ['.wav', '.mp3', '.mp4', '.m4a']
    file_ext = audio.filename.lower().split('.')[-1]
    
    if not (audio.content_type and audio.content_type.startswith("audio/")) and file_ext not in ['wav', 'mp3', 'mp4', 'm4a']:
        raise HTTPException(
            status_code=400, 
            detail=f"सिर्फ audio फाइल भेजो। मिला: {audio.content_type}, फाइल: {audio.filename}"
        )
    
    try:
        # ===== 3. ऑडियो प्रोसेस करो =====
        print("🎵 ऑडियो प्रोसेस हो रहा है...")
        audio_bytes = await audio.read()
        
        if len(audio_bytes) == 0:
            raise HTTPException(status_code=400, detail="खाली फाइल")
        
        import tempfile
        import os
        
        # Save to a temporary file because librosa (soundfile) cannot read m4a/mp3 from memory
        file_ext_with_dot = os.path.splitext(audio.filename)[1]
        with tempfile.NamedTemporaryFile(delete=False, suffix=file_ext_with_dot) as tmp_file:
            tmp_file.write(audio_bytes)
            tmp_file_path = tmp_file.name
            
        try:
            import audioread
            # लिबरोसा से लोड करो
            audio_data, sr = librosa.load(tmp_file_path, sr=16000, duration=10)
        except audioread.exceptions.NoBackendError:
            raise HTTPException(status_code=400, detail="इस सिस्टम में FFmpeg इन्स्टॉल नहीं है। कृपया .m4a की बजाय .wav या .mp3 फ़ाइल अपलोड करें।")
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"फ़ाइल पढ़ने में त्रुटि: {str(e)}")
        finally:
            # Delete temporary file
            if os.path.exists(tmp_file_path):
                os.remove(tmp_file_path)
            # Delete temporary file
            if os.path.exists(tmp_file_path):
                os.remove(tmp_file_path)
        
        # फीचर्स निकालो
        features = extract_features(audio_data, sr)
        
        # ===== 4. प्रेडिक्ट करो =====
        if MODEL is None:
            raise HTTPException(status_code=500, detail="मॉडेल अवेलेबल नहीं है")
            
        proba = MODEL.predict_proba([features])[0]
        is_ai = proba[1] > 0.5
        
        result = {
            "prediction": "AI-generated" if is_ai else "Human",
            "confidence": float(max(proba)),
            "probability_ai": float(proba[1]),
            "probability_human": float(proba[0]),
            "processing_time_ms": int((time.time() - start_time) * 1000)
        }
        
        print(f"✅ रिस्पॉन्स: {result}")
        return result
        
    except HTTPException:
        raise
    except Exception as e:
        print(f"❌ एरर: {str(e)}")
        raise HTTPException(status_code=500, detail=f"प्रोसेसिंग एरर: {str(e)}")

def extract_features(audio, sr):
    """MFCC फीचर्स निकालो"""
    mfccs = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=13)
    return np.mean(mfccs, axis=1)

@app.get("/favicon.ico", include_in_schema=False)
async def favicon():
    return {}

@app.get("/health")
def health_check():
    return {"status": "ready", "model_loaded": MODEL is not None}

@app.get("/")
def root():
    return FileResponse("index.html")