# Emotion Recognition from Speech

## Project Overview
This project detects human emotions from speech audio using Machine Learning and Deep Learning techniques.

It uses the RAVDESS dataset to classify speech into eight emotion categories.

## Technologies Used
- Python
- NumPy
- SciPy
- Scikit-learn
- TensorFlow
- CNN (Convolutional Neural Network)
- SVM (Support Vector Machine)

## Dataset
RAVDESS (Ryerson Audio-Visual Database of Emotional Speech and Song).

The dataset contains 1,440 audio recordings.

## Features
- Audio preprocessing
- MFCC feature extraction
- Emotion classification using SVM
- Emotion classification using CNN
- Prediction from user-selected WAV audio files

## Supported Emotions
1. Neutral
2. Calm
3. Happy
4. Sad
5. Angry
6. Fearful
7. Disgust
8. Surprised

## Project Files
- emotion_recognition.py – SVM training
- predict_emotion.py – SVM prediction
- cnn_emotion_recognition.py – CNN training
- predict_emotion_cnn.py – CNN prediction
- emotion_model.pkl – Trained SVM model
- emotion_cnn_model.keras – Trained CNN model
- emotion_normalization.npz – CNN normalization data
- emotion_labels.json – Emotion labels

## How to Run

Install dependencies:

pip install -r requirements.txt

Train CNN model:

python cnn_emotion_recognition.py

Predict emotion:

python predict_emotion_cnn.py

## Internship
CodeAlpha Machine Learning Internship – Task 2: Emotion Recognition from Speech.
