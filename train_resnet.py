import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import ResNet50
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# --- STEP 1: PREPARE THE DATA ---
# We tell the AI how to read our dog photos
datagen = ImageDataGenerator(
    preprocessing_function=tf.keras.applications.resnet50.preprocess_input,
    validation_split=0.2 
)

# Load Training Photos (80%)
train_generator = datagen.flow_from_directory(
    './data/train',
    target_size=(224, 224),
    batch_size=32,
    class_mode='categorical',
    subset='training'
)

# Load Test Photos (20%)
val_generator = datagen.flow_from_directory(
    './data/train',
    target_size=(224, 224),
    batch_size=32,
    class_mode='categorical',
    subset='validation'
)

# --- STEP 2: BUILD THE SPECIALIST BRAIN ---
# Load the expert brain but "Freeze" it
base_model = ResNet50(weights='imagenet', include_top=False, input_shape=(224, 224, 3))
base_model.trainable = False 

# Add our custom "Dog Breed" layers on top
model = models.Sequential([
    base_model,
    layers.GlobalAveragePooling2D(),
    layers.Dense(1024, activation='relu'),
    layers.Dense(train_generator.num_classes, activation='softmax') 
])

# --- STEP 3: START THE TRAINING ---
model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

print(f"✅ Ready! Training on {train_generator.num_classes} breeds...")

# This is the actual "Learning" part
model.fit(train_generator, validation_data=val_generator, epochs=5)

# --- STEP 4: SAVE THE BRAIN (CRITICAL!) ---
# This saves the AI's knowledge into a file so we can use it in our app
model.save('pawjeevan_model.keras')
print("✅ AI Training Complete! Model saved as 'pawjeevan_model.keras'")