import os
import numpy as np
from sklearn.model_selection import train_test_split
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense

data = []
labels = []

categories = ["fist", "palm", "peace"]

for idx, category in enumerate(categories):
    path = f"landmark_dataset/{category}"

    for file in os.listdir(path):
        if file.endswith(".npy"):
            file_path = os.path.join(path, file)
            sample = np.load(file_path)
            data.append(sample)
            labels.append(idx)

data = np.array(data)
labels = np.array(labels)

x_train, x_test, y_train, y_test = train_test_split(
    data, labels, test_size=0.2
)

model = Sequential([
    Dense(128, activation='relu', input_shape=(63,)),
    Dense(64, activation='relu'),
    Dense(3, activation='softmax')
])

model.compile(optimizer='adam',
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])

model.fit(x_train, y_train, epochs=20, validation_data=(x_test, y_test))

model.save("gesture_landmark_model.h5")

print("Landmark model trained and saved!")