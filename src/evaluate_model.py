import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.metrics import classification_report, confusion_matrix

# Load model
model = load_model("model/stress_model.h5")

# Test directory
test_dir = "FER/test"

# Data generator
datagen = ImageDataGenerator(rescale=1./255)

# Load test data
test_data = datagen.flow_from_directory(
    test_dir,
    target_size=(48, 48),
    color_mode="grayscale",
    batch_size=64,
    class_mode="categorical",
    shuffle=False   # IMPORTANT
)

# Evaluate model
loss, acc = model.evaluate(test_data, verbose=1)

print("\n🎯 Test Accuracy:", round(acc, 4))
print("📉 Test Loss:", round(loss, 4))

# Predictions
predictions = model.predict(test_data, verbose=0)
y_pred = np.argmax(predictions, axis=1)
y_true = test_data.classes

# Class labels
class_labels = list(test_data.class_indices.keys())

print("\n📊 Classification Report:")
print(classification_report(y_true, y_pred, target_names=class_labels))

print("\n🧾 Confusion Matrix:")
print(confusion_matrix(y_true, y_pred))