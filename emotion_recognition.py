import os
import glob
import wave
import numpy as np
from scipy.fftpack import dct
from scipy.signal import resample_poly
from math import gcd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score, classification_report
import joblib
DATASET_PATH = os.path.dirname(os.path.abspath(__file__))
emotion_labels = {"01":"neutral","02":"calm","03":"happy","04":"sad","05":"angry","06":"fearful","07":"disgust","08":"surprised"}
def extract_features(file_path):
    with wave.open(file_path,"rb") as audio:
        sample_rate = audio.getframerate()
        channels = audio.getnchannels()
        audio_data = audio.readframes(audio.getnframes())
    signal = np.frombuffer(audio_data,dtype=np.int16).astype(np.float32)
    if channels > 1:
        signal = signal.reshape(-1,channels).mean(axis=1)
    signal = signal / 32768.0
    if sample_rate != 16000:
        common = gcd(sample_rate,16000)
        signal = resample_poly(signal,16000//common,sample_rate//common)
        sample_rate = 16000
    signal = np.append(signal[0],signal[1:]-0.97*signal[:-1])
    frame_length = int(0.025*sample_rate)
    frame_step = int(0.010*sample_rate)
    if len(signal) < frame_length:
        signal = np.pad(signal,(0,frame_length-len(signal)))
    frames = []
    for start in range(0,len(signal)-frame_length+1,frame_step):
        frames.append(signal[start:start+frame_length])
    frames = np.array(frames)
    frames *= np.hamming(frame_length)
    power = np.abs(np.fft.rfft(frames,n=512))**2/512
    def hz_to_mel(hz):
        return 2595*np.log10(1+hz/700)
    def mel_to_hz(mel):
        return 700*(10**(mel/2595)-1)
    mel_points = np.linspace(hz_to_mel(0),hz_to_mel(8000),28)
    hz_points = mel_to_hz(mel_points)
    bins = np.floor(513*hz_points/sample_rate).astype(int)
    bins = np.clip(bins,0,256)
    filter_bank = np.zeros((26,257))
    for i in range(26):
        left = bins[i]
        center = bins[i+1]
        right = bins[i+2]
        if center > left:
            filter_bank[i,left:center] = np.arange(left,center)-left
            filter_bank[i,left:center] /= center-left
        if right > center:
            filter_bank[i,center:right] = right-np.arange(center,right)
            filter_bank[i,center:right] /= right-center
    energies = np.dot(power,filter_bank.T)
    energies = np.maximum(energies,1e-10)
    log_energies = np.log(energies)
    mfcc = dct(log_energies,type=2,axis=1,norm="ortho")[:,:13]
    features = np.concatenate([np.mean(mfcc,axis=0),np.std(mfcc,axis=0)])
    return features
print("Loading speech dataset...")
X = []
y = []
audio_files = glob.glob(os.path.join(DATASET_PATH,"**","*.wav"),recursive=True)
for file_path in audio_files:
    filename = os.path.basename(file_path)
    parts = filename.split("-")
    if len(parts) == 7 and parts[2] in emotion_labels:
        try:
            features = extract_features(file_path)
            X.append(features)
            y.append(emotion_labels[parts[2]])
        except Exception as error:
            print("Skipped:",filename,error)
if len(X) == 0:
    print("No audio files found. Check the dataset folder.")
    exit()
X = np.array(X)
y = np.array(y)
print("Total audio files:",len(X))
print("Training model...")
X_train,X_test,y_train,y_test = train_test_split(X,y,test_size=0.2,random_state=42,stratify=y)
model = make_pipeline(StandardScaler(),SVC(kernel="rbf",C=10,gamma="scale"))
model.fit(X_train,y_train)
predictions = model.predict(X_test)
accuracy = accuracy_score(y_test,predictions)
print("\nModel Training Completed!")
print("Accuracy:",round(accuracy*100,2),"%")
print("\nClassification Report:")
print(classification_report(y_test,predictions))
joblib.dump(model,"emotion_model.pkl")
print("Model saved as emotion_model.pkl")