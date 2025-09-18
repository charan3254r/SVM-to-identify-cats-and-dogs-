import os
import cv2
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import classification_report, accuracy_score

# Path to dataset (update this path to where your dataset is stored)
DATADIR = "dataset"  # Example: "kagglecatsanddogs_3367a/PetImages"
CATEGORIES = ["Cat", "Dog"]

IMG_SIZE = 64  # Resize images to 64x64 for faster training

# Load data
data = []
labels = []

for category in CATEGORIES:
    path = os.path.join(DATADIR, category)
    class_num = CATEGORIES.index(category)  # 0 for Cat, 1 for Dog
    
    for img in os.listdir(path):
        try:
            img_array = cv2.imread(os.path.join(path, img), cv2.IMREAD_GRAYSCALE)
            resized_array = cv2.resize(img_array, (IMG_SIZE, IMG_SIZE))
            data.append(resized_array.flatten())  # Flatten to 1D for SVM
            labels.append(class_num)
        except Exception as e:
            continue

# Convert to numpy arrays
X = np.array(data)
y = np.array(labels)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train SVM
print("Training SVM...")
svm = SVC(kernel='linear')  # You can also try 'rbf' or 'poly'
svm.fit(X_train, y_train)

# Predictions
y_pred = svm.predict(X_test)

# Evaluation
print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred, target_names=CATEGORIES))
