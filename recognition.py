import os
import tensorflow as tf
import numpy as np

# Define paths (adjusted for your Windows path)
DATASET_PATH = "E:/mca/spec-project/AR_Campus_Navigator/dataset/"
MODEL_PATH = "E:/mca/spec-project/AR_Campus_Navigator/models/"
os.makedirs(MODEL_PATH, exist_ok=True)

# Function to pad images to square using TensorFlow
def pad_to_square(image):
    h, w = tf.shape(image)[0], tf.shape(image)[1]
    size = tf.maximum(h, w)
    paddings = [[(size - h) // 2, (size - h + 1) // 2], [(size - w) // 2, (size - w + 1) // 2], [0, 0]]
    return tf.pad(image, paddings, mode="CONSTANT")

# Function to parse TFRecord with debug
def parse_tfrecord(example):
    # Try common label keys used by Roboflow
    feature_description_options = [
        {"image/encoded": tf.io.FixedLenFeature([], tf.string),
         "image/class/label": tf.io.FixedLenFeature([], tf.int64),
         "image/filename": tf.io.FixedLenFeature([], tf.string)},
        {"image/encoded": tf.io.FixedLenFeature([], tf.string),
         "image/object/class/label": tf.io.FixedLenFeature([], tf.int64),
         "image/filename": tf.io.FixedLenFeature([], tf.string)},
        {"image/encoded": tf.io.FixedLenFeature([], tf.string),
         "class/label": tf.io.FixedLenFeature([], tf.int64),
         "image/filename": tf.io.FixedLenFeature([], tf.string)}
    ]
    
    for desc in feature_description_options:
        try:
            example = tf.io.parse_single_example(example, desc)
            label_key = next(k for k in desc.keys() if k.endswith("/label"))
            image = tf.image.decode_jpeg(example["image/encoded"], channels=3)
            label = tf.cast(example[label_key], tf.int32) - 1  # Adjust for 0-based indexing
            tf.print(f"Debug: Parsed example - Label key: {label_key}, Label value: ", label, output_stream=sys.stdout)
            return image, label
        except tf.errors.InvalidArgumentError:
            continue
    raise ValueError("No valid label key found in TFRecord. Check objects_label_map.pbtxt and feature structure.")

def preprocess_image(image, label):
    image = pad_to_square(image)
    image = tf.image.resize(image, [224, 224])
    image = tf.cast(image, tf.float32) / 255.0
    return image, label

# Load and preprocess TFRecord datasets
train_dataset = tf.data.TFRecordDataset(os.path.join(DATASET_PATH, "train/objects.tfrecord"))
test_dataset = tf.data.TFRecordDataset(os.path.join(DATASET_PATH, "test/objects.tfrecord"))

# Debug: Take a small sample to inspect
train_sample = train_dataset.take(5).map(parse_tfrecord)
for image, label in train_sample:
    tf.print("Sample debug: Label value: ", label, output_stream=sys.stdout)

train_parsed = train_dataset.map(parse_tfrecord)
test_parsed = test_dataset.map(parse_tfrecord)
train_preprocessed = train_parsed.map(preprocess_image)
test_preprocessed = test_parsed.map(preprocess_image)

# Split train into train and validation (80/20 within train set)
train_size = sum(1 for _ in train_dataset)
train_size = int(0.8 * train_size)
train_dataset_final = train_preprocessed.shuffle(train_size).take(train_size).batch(32).prefetch(tf.data.AUTOTUNE)
val_dataset = train_preprocessed.skip(train_size).batch(32).prefetch(tf.data.AUTOTUNE)
test_dataset_final = test_preprocessed.batch(32).prefetch(tf.data.AUTOTUNE)

# Augmentation function
def augment_image(image, label):
    image = tf.image.random_flip_left_right(image)
    image = tf.image.rot90(image, tf.random.uniform(shape=[], minval=0, maxval=4, dtype=tf.int32))
    image = tf.image.random_brightness(image, max_delta=0.3)
    image = tf.image.random_contrast(image, lower=0.8, upper=1.2)
    return image, label

train_dataset_final = train_dataset_final.map(augment_image).prefetch(tf.data.AUTOTUNE)

# Build and fine-tune MobileNetV3
model = tf.keras.applications.MobileNetV3Small(weights="imagenet", include_top=False, input_shape=(224, 224, 3))
model.trainable = True
for layer in model.layers[:-20]:
    layer.trainable = False
model = tf.keras.Sequential([
    model,
    tf.keras.layers.GlobalAveragePooling2D(),
    tf.keras.layers.Dense(128, activation="relu"),
    tf.keras.layers.Dropout(0.2),
    tf.keras.layers.Dense(6, activation="softmax")  # Adjust to 6 classes
])
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.0001),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

# Train with early stopping
early_stopping = tf.keras.callbacks.EarlyStopping(monitor="val_accuracy", patience=5, restore_best_weights=True)
history = model.fit(
    train_dataset_final,
    validation_data=val_dataset,
    epochs=50,
    callbacks=[early_stopping]
)

# Evaluate on test set
test_loss, test_accuracy = model.evaluate(test_dataset_final)
print(f"Test Accuracy: {test_accuracy*100:.2f}%")
model.save(os.path.join(MODEL_PATH, "building_recognition.h5"))

# Export to TensorFlow Lite
converter = tf.lite.TFLiteConverter.from_keras_model(model)
converter.optimizations = [tf.lite.Optimize.DEFAULT]
tflite_model = converter.convert()
with open(os.path.join(MODEL_PATH, "building_recognition.tflite"), "wb") as f:
    f.write(tflite_model)

# Save class labels for Unity (from objects_label_map.pbtxt)
class_labels = {0: "Birds_Park", 1: "Block_1", 2: "Block_4", 3: "Ground", 4: "R&D", 5: "Womens_Hostel"}  # Adjust based on objects_label_map.pbtxt
with open(os.path.join(MODEL_PATH, "class_labels.json"), "w") as f:
    import json
    json.dump(class_labels, f)