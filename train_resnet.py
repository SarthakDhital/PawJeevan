import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import ResNet50
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# 1. SET UP THE DATA GENERATOR (The Conveyor Belt)
# This resizes images to 224x224 and handles the ResNet math
datagen = ImageDataGenerator(
    preprocessing_function=tf.keras.applications.resnet50.preprocess_input,
    validation_split=0.2  # Sets aside 20% of images for a "Final Exam"
)

train_generator = datagen.flow_from_directory(
    './data/train',
    target_size=(224, 224),
    batch_size=32,
    class_mode='categorical',
    subset='training'
)

val_generator = datagen.flow_from_directory(
    './data/train',
    target_size=(224, 224),
    batch_size=32,
    class_mode='categorical',
    subset='validation'
)

# 2. BUILD THE MODEL (Transfer Learning)
base_model = ResNet50(weights='imagenet', include_top=False, input_shape=(224, 224, 3))
base_model.trainable = False  # Freeze the "old" brain so it doesn't forget

model = models.Sequential([
    base_model,
    layers.GlobalAveragePooling2D(),
    layers.Dense(1024, activation='relu'),
    layers.Dense(train_generator.num_classes, activation='softmax') # Final layer fits your breed count
])

# 3. COMPILE & START
model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

print("✅ Model is built! Ready to train on", train_generator.num_classes, "breeds.")

# To start training, uncomment the line below:
# model.fit(train_generator, validation_data=val_generator, epochs=5)