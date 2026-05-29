import cv2
import mediapipe as mp
import numpy as np
import os

gesture_name = "peace"
save_path = f"landmark_dataset/{gesture_name}"
os.makedirs(save_path, exist_ok=True)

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

count = 0

while True:
    ret, frame = cap.read()
    if not ret:
        break

    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame)

    result = landmarker.detect_for_video(mp_image, int(cv2.getTickCount()))

    if result.hand_landmarks:
        for hand in result.hand_landmarks:
            data = []

            for lm in hand:
                data.append(lm.x)
                data.append(lm.y)
                data.append(lm.z)

            np.save(f"{save_path}/{count}.npy", np.array(data))
            print("Saved:", count)
            count += 1

    cv2.imshow("Landmark Collection", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()