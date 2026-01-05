import os
import tensorflow as tf
from tensorflow.keras.applications.resnet50 import ResNet50, preprocess_input, decode_predictions
from tensorflow.keras.preprocessing import image
import numpy as np

# 1. Check if TensorFlow is working
print("--- System Check ---")
print(f"TensorFlow Version: {tf.__version__}")

# 2. Load the ResNet50 Model (This will download about 98MB the first time)
print("\n--- Loading AI Model ---")
print("Loading ResNet50 'Brain'...")
model = ResNet50(weights='imagenet')
print("✅ ResNet50 Loaded Successfully!")

# 3. List your Dog Folders
print("\n--- Project Data Check ---")
train_path = './data/train'
if os.path.exists(train_path):
    folders = [f for f in os.listdir(train_path) if os.path.isdir(os.path.join(train_path, f))]
    print(f"I found {len(folders)} dog breeds in your training folder: {folders}")
else:
    print("❌ Warning: ./data/train folder not found!")

print("\nEverything looks ready for training!")