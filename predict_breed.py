import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing import image
from tensorflow.keras.applications.resnet50 import preprocess_input
import os
import tkinter as tk
from tkinter import filedialog

# 1. LOAD THE SAVED BRAIN
model = tf.keras.models.load_model('pawjeevan_model.keras')

# 2. MAP THE LABELS
train_path = './data/train'
class_names = sorted([f for f in os.listdir(train_path) if os.path.isdir(os.path.join(train_path, f))])

def get_image_path():
    """Triggers a windows/mac file picker to select an image."""
    root = tk.Tk()
    root.withdraw() # Hide the main tiny tkinter window
    print("📂 Opening file picker... please select a dog photo.")
    file_path = filedialog.askopenfilename(
        title="Select a Dog Image",
        filetypes=[("Image files", "*.jpg *.jpeg *.png")]
    )
    return file_path

def predict_selected_dog():
    # Step A: Get path dynamically
    img_path = get_image_path()
    
    if not img_path:
        print("❌ No file selected. Exiting.")
        return

    # Step B: Process the image
    img = image.load_img(img_path, target_size=(224, 224))
    img_array = image.img_to_array(img)
    img_batch = np.expand_dims(img_array, axis=0)
    img_preprocessed = preprocess_input(img_batch)
    
    # Step C: The Guess
    predictions = model.predict(img_preprocessed)
    score_index = np.argmax(predictions[0])
    breed_name = class_names[score_index]
    confidence = predictions[0][score_index] * 100

    print("\n" + "="*30)
    print(f"🐶 BREED: {breed_name}")
    print(f"📊 CONFIDENCE: {confidence:.2f}%")
    print("="*30 + "\n")

# RUN IT
if __name__ == "__main__":
    predict_selected_dog()