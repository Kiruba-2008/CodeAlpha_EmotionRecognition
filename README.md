# CodeAlpha Emotion Recognition from Speech

## Project Overview
This project is developed as part of the CodeAlpha Machine Learning Internship. It identifies human emotions from speech audio files using machine learning and speech signal processing techniques.

## Project Objectives
- Recognize emotions from speech audio.
- Extract meaningful audio features using MFCC.
- Train a machine learning model to classify emotions.
- Predict emotions from selected WAV audio files.

## Technologies Used
- Python 3.12
- NumPy
- SciPy
- Scikit-learn
- Joblib
- Tkinter

## Dataset
RAVDESS (Ryerson Audio-Visual Database of Emotional Speech and Song).

The dataset contains speech recordings representing different emotional categories.

## Emotion Categories
1. Neutral
2. Calm
3. Happy
4. Sad
5. Angry
6. Fearful
7. Disgust
8. Surprised

## Feature Extraction
Mel-Frequency Cepstral Coefficients (MFCC) are extracted from audio signals to identify important speech characteristics.

## Machine Learning Algorithm
Support Vector Machine (SVM) is used to classify the extracted audio features into emotion categories.

## Model Performance
The SVM model achieved an accuracy of approximately 72.57% based on the project's recorded evaluation.

## Project Files
- `emotion_recognition.py` – Trains the emotion recognition model.
- `predict_emotion.py` – Predicts emotions from selected audio files.
- `emotion_model.pkl` – Saved trained SVM model.
- `emotion_labels.json` – Emotion label information.
- `README.md` – Project documentation.

## How to Run the Project

### 1. Train the Model
Run the following command to train the model:

```bash
python emotion_recognition.py
```

### 2. Predict Emotion
Run the following command:

```bash
python predict_emotion.py
```

Select a WAV audio file when the file selection window opens. The predicted emotion will be displayed in the terminal.

## Result
The project extracts speech features and uses the trained SVM model to predict the emotional category of an audio recording.

## Note
The predictions are experimental and may vary depending on the audio quality and dataset.