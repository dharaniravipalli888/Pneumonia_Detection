from dataset import train_ds, val_ds
from model import build_model
from config import *

import tensorflow as tf
print("="*50)
gpu_devices = tf.config.list_physical_devices('GPU')
if gpu_devices:
    print(f"✅ GPU DETECTED: {gpu_devices[0].name}")
else:
    print("❌ NO GPU DETECTED! Training will run on CPU (Slow).")
print("="*50)

from tensorflow.keras.callbacks import (
    EarlyStopping,
    ModelCheckpoint
)

model = build_model()

callbacks = [
    EarlyStopping(
        monitor="val_loss",
        patience=5,
        restore_best_weights=True
    ),

    ModelCheckpoint(
        MODEL_PATH,
        save_best_only=True,
        save_weights_only=True
    )
]

history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
    callbacks=callbacks
)