# CodeAlpha Emotion Recognition from Speech

## Project Overview
This project is developed as part of the CodeAlpha Machine Learning Internship. It identifies human emotions from speech audio recordings using Machine Learning techniques.

## Objectives
- Recognize emotions from speech recordings.
- Extract audio features using MFCC.
- Train a Support Vector Machine (SVM) classifier.
- Predict emotions from selected WAV audio files.

## Technologies Used
- Python 3.12
- NumPy
- SciPy
- Scikit-learn
- Joblib
- Tkinter

## Dataset
RAVDESS Speech Emotion Dataset.

The model uses 1,440 audio recordings and recognizes eight emotions:
- Neutral
- Calm
- Happy
- Sad
- Angry
- Fearful
- Disgust
- Surprised

## Machine Learning Algorithm
Support Vector Machine (SVM).

## Feature Extraction
Mel-Frequency Cepstral Coefficients (MFCC).

## Model Performance
- Accuracy: 72.57%
- Training and testing split: 80:20

## Project Files
- `emotion_recognition.py` – Extracts audio features and trains the model.
- `predict_emotion.py` – Predicts emotions from selected audio recordings.
- `emotion_model.pkl` – Saved trained model.
- `README.md` – Project documentation.

## How to Run
1. Install the required Python libraries.
2. Download and extract the RAVDESS speech dataset into the project folder.
3. Run `python emotion_recognition.py`.
4. Run `python predict_emotion.py`.
5. Select a WAV audio file to predict its emotion.

## Result
The model successfully classifies speech recordings into eight emotion categories and achieved 72.57% accuracy on the test split.

## Note
This project is an educational machine learning implementation. Emotion predictions are experimental and may not represent a person's actual emotional state.