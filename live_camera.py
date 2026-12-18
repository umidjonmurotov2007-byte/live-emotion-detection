from collections import deque, Counter
from pathlib import Path
import cv2
import numpy as np
import tensorflow as tf

MODEL_PATH = Path("models/emotion_model.keras")
NAMES_PATH = Path("models/class_names.txt")
if not MODEL_PATH.exists() or not NAMES_PATH.exists():
    raise FileNotFoundError("Avval py -3.14 train.py buyrug'ini bajaring.")
model = tf.keras.models.load_model(MODEL_PATH)
class_names = NAMES_PATH.read_text(encoding="utf-8").splitlines()
cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
face_detector = cv2.CascadeClassifier(cascade_path)
if face_detector.empty():
    raise RuntimeError("Haar yuz aniqlagichi yuklanmadi.")
camera = cv2.VideoCapture(0, cv2.CAP_DSHOW)
if not camera.isOpened():
    camera = cv2.VideoCapture(0)
if not camera.isOpened():
    raise RuntimeError("Kamera ochilmadi.")
history = deque(maxlen=9)
print("LIVE EMOTION DETECTION ISHLAYAPTI. Chiqish: Q")
try:
    while True:
        ok, frame = camera.read()
        if not ok: break
        frame = cv2.flip(frame, 1)
        gray = cv2.equalizeHist(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
        faces = face_detector.detectMultiScale(gray, 1.08, 5, minSize=(70,70))
        if len(faces) == 0:
            history.clear()
            cv2.putText(frame, "FACE NOT DETECTED", (20,40), cv2.FONT_HERSHEY_SIMPLEX, .8, (0,0,255), 2)
        for (x,y,w,h) in faces:
            px,py = int(w*.08),int(h*.08)
            x1,y1=max(0,x-px),max(0,y-py)
            x2,y2=min(frame.shape[1],x+w+px),min(frame.shape[0],y+h+py)
            face=cv2.resize(frame[y1:y2,x1:x2],(128,128))
            face=cv2.cvtColor(face,cv2.COLOR_BGR2RGB).astype("float32")
            probs=model.predict(np.expand_dims(face,0),verbose=0)[0]
            idx=int(np.argmax(probs)); history.append(class_names[idx])
            stable=Counter(history).most_common(1)[0][0]
            score=float(probs[class_names.index(stable)])*100
            label=f"{stable.upper()} {score:.1f}%" if float(probs[idx])>=.45 else "UNCERTAIN"
            cv2.rectangle(frame,(x1,y1),(x2,y2),(0,220,0),2)
            cv2.putText(frame,label,(x1+5,max(22,y1-9)),cv2.FONT_HERSHEY_SIMPLEX,.65,(0,255,0),2)
        cv2.imshow("Live Emotion Detection AI",frame)
        if cv2.waitKey(1)&0xFF==ord("q"): break
finally:
    camera.release(); cv2.destroyAllWindows()
