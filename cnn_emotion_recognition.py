
import os
import glob
import json
import numpy as np
import tensorflow as tf

from scipy.io import wavfile
from scipy.signal import resample_poly, stft
from scipy.fftpack import dct
from sklearn.model_selection import GroupShuffleSplit
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import classification_report, accuracy_score

# -------------------------------
# 1. SETTINGS
# -------------------------------

SAMPLE_RATE = 22050
DURATION = 4
N_MFCC = 40
MAX_FRAMES = 400

LABELS = {
    "01": "neutral",
    "02": "calm",
    "03": "happy",
    "04": "sad",
    "05": "angry",
    "06": "fearful",
    "07": "disgust",
    "08": "surprised"
}

tf.keras.utils.set_random_seed(42)


# -------------------------------
# 2. AUDIO PREPROCESSING
# -------------------------------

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
        audio = resample_poly(
            audio,
            SAMPLE_RATE,
            sr
        )

    required_length = SAMPLE_RATE * DURATION

    if len(audio) > required_length:
        audio = audio[:required_length]
    else:
        audio = np.pad(
            audio,
            (0, required_length - len(audio))
        )

    return audio


# -------------------------------
# 3. MFCC FEATURE EXTRACTION
# -------------------------------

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


# -------------------------------
# 4. LOAD RAVDESS DATASET
# -------------------------------

X = []
y = []
groups = []

files = glob.glob(
    os.path.join("Actor_*", "*.wav")
)

print("Total audio files:", len(files))

for file_path in files:

    filename = os.path.basename(file_path)

    parts = filename.split("-")

    if len(parts) < 7:
        continue

    emotion_code = parts[2]

    if emotion_code not in LABELS:
        continue

    try:
        audio = load_audio(file_path)

        mfcc = extract_mfcc(audio)

        X.append(mfcc)

        y.append(
            list(LABELS.keys()).index(emotion_code)
        )

        actor_name = os.path.basename(
            os.path.dirname(file_path)
        )

        groups.append(actor_name)

    except Exception as error:
        print("Skipping:", file_path, error)


X = np.array(X, dtype=np.float32)
y = np.array(y, dtype=np.int32)
groups = np.array(groups)

print("Features shape:", X.shape)
print("Labels shape:", y.shape)


# -------------------------------
# 5. SPLIT DATA BY ACTOR
# -------------------------------

split1 = GroupShuffleSplit(
    n_splits=1,
    test_size=0.20,
    random_state=42
)

train_val_index, test_index = next(
    split1.split(X, y, groups)
)

X_train_val = X[train_val_index]
y_train_val = y[train_val_index]
groups_train_val = groups[train_val_index]

X_test = X[test_index]
y_test = y[test_index]


split2 = GroupShuffleSplit(
    n_splits=1,
    test_size=0.20,
    random_state=42
)

train_index, val_index = next(
    split2.split(
        X_train_val,
        y_train_val,
        groups_train_val
    )
)

X_train = X_train_val[train_index]
y_train = y_train_val[train_index]

X_val = X_train_val[val_index]
y_val = y_train_val[val_index]


# -------------------------------
# 6. NORMALIZE FEATURES
# -------------------------------

mean = np.mean(X_train)
std = np.std(X_train) + 1e-8

X_train = (X_train - mean) / std
X_val = (X_val - mean) / std
X_test = (X_test - mean) / std

X_train = X_train[..., np.newaxis]
X_val = X_val[..., np.newaxis]
X_test = X_test[..., np.newaxis]

np.savez(
    "emotion_normalization.npz",
    mean=mean,
    std=std
)


# -------------------------------
# 7. CLASS WEIGHTS
# -------------------------------

classes = np.unique(y_train)

weights = compute_class_weight(
    class_weight="balanced",
    classes=classes,
    y=y_train
)

class_weights = dict(
    zip(classes, weights)
)


# -------------------------------
# 8. BUILD CNN MODEL
# -------------------------------

model = tf.keras.Sequential([

    tf.keras.layers.Input(
        shape=(N_MFCC, MAX_FRAMES, 1)
    ),

    tf.keras.layers.Conv2D(
        32, (3, 3),
        padding="same",
        activation="relu"
    ),

    tf.keras.layers.BatchNormalization(),

    tf.keras.layers.MaxPooling2D((2, 2)),

    tf.keras.layers.Conv2D(
        64, (3, 3),
        padding="same",
        activation="relu"
    ),

    tf.keras.layers.BatchNormalization(),

    tf.keras.layers.MaxPooling2D((2, 2)),

    tf.keras.layers.Conv2D(
        128, (3, 3),
        padding="same",
        activation="relu"
    ),

    tf.keras.layers.BatchNormalization(),

    tf.keras.layers.MaxPooling2D((2, 2)),

    tf.keras.layers.GlobalAveragePooling2D(),

    tf.keras.layers.Dense(
        128,
        activation="relu"
    ),

    tf.keras.layers.Dropout(0.4),

    tf.keras.layers.Dense(
        8,
        activation="softmax"
    )
])


# -------------------------------
# 9. COMPILE MODEL
# -------------------------------

model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=0.0005
    ),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()


# -------------------------------
# 10. TRAIN MODEL
# -------------------------------

callbacks = [

    tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=8,
        restore_best_weights=True
    ),

    tf.keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=4,
        min_lr=0.00001
    ),

    tf.keras.callbacks.ModelCheckpoint(
        "emotion_cnn_model.keras",
        monitor="val_loss",
        save_best_only=True
    )
]


history = model.fit(
    X_train,
    y_train,
    validation_data=(X_val, y_val),
    epochs=50,
    batch_size=32,
    class_weight=class_weights,
    callbacks=callbacks
)


# -------------------------------
# 11. TEST MODEL
# -------------------------------

model = tf.keras.models.load_model(
    "emotion_cnn_model.keras"
)

predictions = model.predict(X_test)

predicted_labels = np.argmax(
    predictions,
    axis=1
)

accuracy = accuracy_score(
    y_test,
    predicted_labels
)

print("\nCNN TEST ACCURACY:", accuracy * 100, "%")

print("\nCLASSIFICATION REPORT:\n")

print(
    classification_report(
        y_test,
        predicted_labels,
        labels=list(range(8)),
        target_names=list(LABELS.values()),
        zero_division=0
    )
)


# -------------------------------
# 12. SAVE MODEL LABELS
# -------------------------------

with open(
    "emotion_labels.json",
    "w"
) as file:

    json.dump(
        LABELS,
        file,
        indent=4
    )


print("\nCNN TRAINING COMPLETED!")
print("Model saved successfully.")

