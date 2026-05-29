import cv2
import numpy as np
import tensorflow as tf
import mediapipe as mp
from collections import deque

# Load model
model = tf.keras.models.load_model("gesture_landmark_model.h5")
categories = ["fist", "palm", "peace"]

# Smooth prediction buffer
history = deque(maxlen=10)

# MediaPipe Tasks API
BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
RunningMode = mp.tasks.vision.RunningMode

options = HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path="hand_landmarker.task"),
    running_mode=RunningMode.VIDEO,
    num_hands=1
)

landmarker = HandLandmarker.create_from_options(options)

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame)

    result = landmarker.detect_for_video(mp_image, int(cv2.getTickCount()))

    label = "No Hand"

    if result.hand_landmarks:
        hand = result.hand_landmarks[0]

        data = []

        for lm in hand:
            data.append(lm.x)
            data.append(lm.y)
            data.append(lm.z)

        data = np.array(data)

        # normalize safely
        data = (data - np.min(data)) / (np.max(data) - np.min(data) + 1e-6)

        data = data.reshape(1, -1)

        prediction = model.predict(data, verbose=0)[0]

        class_index = np.argmax(prediction)

        # add to history (SMOOTHING)
        history.append(class_index)

        final_class = max(set(history), key=list(history).count)
        confidence = prediction[final_class]

        if confidence > 0.70:
            label = f"{categories[final_class]} ({confidence:.2f})"
        else:
            label = "Not Sure"

    cv2.putText(frame, label, (50, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 1,
                (0, 255, 0), 2)

    cv2.imshow("Stable Gesture Recognition", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()