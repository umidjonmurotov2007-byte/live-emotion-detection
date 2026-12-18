from pathlib import Path
import tensorflow as tf
from tensorflow.keras import layers, models

DATASET_DIR = Path("dataset")
MODEL_DIR = Path("models")
IMG_SIZE = (128, 128)
BATCH_SIZE = 16
EPOCHS = 25

if not DATASET_DIR.exists():
    raise FileNotFoundError("dataset papkasi topilmadi.")

for name in ["angry", "beqiliq", "happy", "neutral", "sad"]:
    folder = DATASET_DIR / name
    count = sum(len(list(folder.glob(ext))) for ext in ("*.jpg", "*.jpeg", "*.png"))
    print(f"{name}: {count} ta rasm")
    if count == 0:
        raise RuntimeError(f"{folder} ichida rasm topilmadi")

train_ds = tf.keras.utils.image_dataset_from_directory(
    str(DATASET_DIR), validation_split=0.2, subset="training",
    seed=42, image_size=IMG_SIZE, batch_size=BATCH_SIZE, label_mode="int")
val_ds = tf.keras.utils.image_dataset_from_directory(
    str(DATASET_DIR), validation_split=0.2, subset="validation",
    seed=42, image_size=IMG_SIZE, batch_size=BATCH_SIZE, label_mode="int")
class_names = train_ds.class_names
AUTOTUNE = tf.data.AUTOTUNE
train_ds = train_ds.shuffle(300).prefetch(AUTOTUNE)
val_ds = val_ds.prefetch(AUTOTUNE)

model = models.Sequential([
    layers.Input(shape=(128, 128, 3)), layers.Rescaling(1./255),
    layers.RandomFlip("horizontal"), layers.RandomRotation(0.04),
    layers.RandomZoom(0.08),
    layers.Conv2D(32, 3, padding="same", activation="relu"), layers.MaxPooling2D(),
    layers.Conv2D(64, 3, padding="same", activation="relu"), layers.MaxPooling2D(),
    layers.Conv2D(128, 3, padding="same", activation="relu"), layers.MaxPooling2D(),
    layers.Conv2D(128, 3, padding="same", activation="relu"), layers.MaxPooling2D(),
    layers.GlobalAveragePooling2D(), layers.Dense(128, activation="relu"),
    layers.Dropout(0.4), layers.Dense(len(class_names), activation="softmax")])
model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
MODEL_DIR.mkdir(exist_ok=True)
callbacks = [
    tf.keras.callbacks.ModelCheckpoint(str(MODEL_DIR/"best_emotion_model.keras"),
        monitor="val_accuracy", save_best_only=True, mode="max"),
    tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=6, restore_best_weights=True)]
model.fit(train_ds, validation_data=val_ds, epochs=EPOCHS, callbacks=callbacks)
model.save(MODEL_DIR/"emotion_model.keras")
(MODEL_DIR/"class_names.txt").write_text("\n".join(class_names), encoding="utf-8")
print("O'QITISH TUGADI.")
