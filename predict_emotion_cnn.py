
import os
import json
import numpy as np
import tensorflow as tf

from scipy.io import wavfile
from scipy.signal import resample_poly, stft
from scipy.fftpack import dct
from tkinter import Tk, filedialog

SAMPLE_RATE = 22050
DURATION = 4
N_MFCC = 40
MAX_FRAMES = 400

# Load trained CNN model
model = tf.keras.models.load_model("emotion_cnn_model.keras")

# Load normalization values
normalization = np.load("emotion_normalization.npz")
mean = normalization["mean"]
std = normalization["std"]

# Load emotion labels
with open("emotion_labels.json", "r") as file:
    labels = json.load(file)

emotion_names = list(labels.values())


def load_audio(file_path):

    sr, audio = wavfile.read(file_path)

    if audio.ndim > 1:
        audio = np.mean(audio, axis=1)

    if np.issubdtype(audio.dtype, np.integer):
        info = np.iinfo(audio.dtype)
        scale = max(abs(info.min), info.max)
        audio = audio.astype(np.float32) / scale
    else:
        audio = audio.astype(np.float32)

    if sr != SAMPLE_RATE:
        audio = resample_poly(audio, SAMPLE_RATE, sr)

    required_length = SAMPLE_RATE * DURATION

    if len(audio) > required_length:
        audio = audio[:required_length]
    else:
        audio = np.pad(
            audio,
            (0, required_length - len(audio))
        )

    return audio


def extract_mfcc(audio):

    frequencies, times, spectrum = stft(
        audio,
        fs=SAMPLE_RATE,
        nperseg=512,
        noverlap=292,
        nfft=512
    )

    power = np.abs(spectrum) ** 2

    mel_points = np.linspace(
        0,
        2595 * np.log10(1 + (SAMPLE_RATE / 2) / 700),
        N_MFCC + 2
    )

    hz_points = 700 * (
        10 ** (mel_points / 2595) - 1
    )

    bins = np.floor(
        hz_points * 512 / SAMPLE_RATE
    ).astype(int)

    filter_bank = np.zeros(
        (N_MFCC, len(frequencies))
    )

    for i in range(1, N_MFCC + 1):

        left = bins[i - 1]
        center = bins[i]
        right = bins[i + 1]

        for j in range(left, center):
            if center > left and j < len(frequencies):
                filter_bank[i - 1, j] = (
                    j - left
                ) / (center - left)

        for j in range(center, right):
            if right > center and j < len(frequencies):
                filter_bank[i - 1, j] = (
                    right - j
                ) / (right - center)

    mel_energy = np.dot(filter_bank, power)

    log_mel = np.log(mel_energy + 1e-9)

    mfcc = dct(
        log_mel,
        type=2,
        axis=0,
        norm="ortho"
    )[:N_MFCC, :]

    if mfcc.shape[1] > MAX_FRAMES:
        mfcc = mfcc[:, :MAX_FRAMES]

    elif mfcc.shape[1] < MAX_FRAMES:
        mfcc = np.pad(
            mfcc,
            ((0, 0), (0, MAX_FRAMES - mfcc.shape[1]))
        )

    return mfcc.astype(np.float32)


# Select audio file
root = Tk()
root.withdraw()

file_path = filedialog.askopenfilename(
    filetypes=[("WAV Audio Files", "*.wav")]
)

if file_path:

    audio = load_audio(file_path)

    mfcc = extract_mfcc(audio)

    mfcc = (mfcc - mean) / std

    mfcc = mfcc[np.newaxis, ..., np.newaxis]

    predictions = model.predict(mfcc, verbose=0)

    predicted_index = np.argmax(predictions[0])

    print("\nPredicted Emotion:", emotion_names[predicted_index])
    print(
        "Confidence:",
        round(float(predictions[0][predicted_index]) * 100, 2),
        "%"
    )

else:
    print("No audio file selected.")
