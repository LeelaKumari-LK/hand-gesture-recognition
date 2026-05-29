# 🖐️ Hand Gesture Recognition using Machine Learning

## 🚀 Project Overview
This project is a real-time hand gesture recognition system that uses MediaPipe hand landmarks and a TensorFlow neural network to classify gestures using webcam input.

It detects:
- ✊ Fist  
- ✋ Palm  
- ✌️ Peace  

---

## 🧠 How It Works

1. Captures live video from webcam  
2. Detects 21 hand landmarks using MediaPipe  
3. Converts landmarks into numerical features  
4. Trains a neural network model using TensorFlow  
5. Predicts gestures in real time  

---

## 🛠️ Tech Stack

- Python 🐍  
- OpenCV 🎥  
- MediaPipe 🤖  
- TensorFlow / Keras 🔥  
- NumPy  

---

## 📁 Project Structure

Hand-Gesture-Project/
│
├── collect_landmarks.py # Collect dataset using hand landmarks
├── train_landmark_model.py # Train ML model
├── predict_landmark.py # Real-time prediction
├── landmark_dataset/ # Dataset (fist, palm, peace)
├── gesture_landmark_model.h5 # Trained model (optional local)
├── hand_landmarker.task # MediaPipe model file
└── README.md


---

## ⚙️ How to Run

1️⃣ Install dependencies
pip install opencv-python mediapipe tensorflow numpy scikit-learn

2️⃣ Collect dataset
python collect_landmarks.py

3️⃣ Train model
python train_landmark_model.py

4️⃣ Run real-time prediction
python predict_landmark.py


 ## 🎯 Features
Real-time hand tracking
Landmark-based gesture recognition (21 keypoints)
Stable predictions using smoothing
Works in different lighting conditions
Fast and lightweight

 ## 📌 Future Improvements
Add more gestures (OK, thumbs up, stop, etc.)
Improve accuracy with more data
Deploy as web app (Flask / Streamlit)
Mobile app integration
UI dashboard for predictions

👨‍💻 Author
Developed by Leela


 ## ⭐ Support

If you like this project, give it a ⭐ on GitHub
