import tensorflow as tf
from tensorflow.keras.preprocessing import image
import numpy as np
import os

# 1. Model Load Karna (Jo humne abhi save kiya tha)
model = tf.keras.models.load_model('emotion_classifier.h5')

# 2. Labels ki List (Inka order wahi hona chahiye jo folders ka tha)
labels = ['happy', 'neutral', 'sad']

def predict_emotion(img_path):
    # Image ko AI ke size (224x224) mein lana
    img = image.load_img(img_path, target_size=(224, 224))
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0) # Batch dimension add karna
    img_array /= 255.0 # Normalization

    # Prediction
    prediction = model.predict(img_array)
    result = labels[np.argmax(prediction)]
    confidence = np.max(prediction) * 100

    print(f"\n--- Result ---")
    print(f"Emotion: {result.upper()}")
    print(f"Confidence: {confidence:.2f}%")

# 3. Test karne ke liye image ka rasta
# Naila, yahan apni kisi bhi ek image ka sahi path likhen:
test_image = "Dataset/happy/im0.png" 

if os.path.exists(test_image):
    predict_emotion(test_image)
else:
    print(f"Error: Image nahi mili is path par: {test_image}")