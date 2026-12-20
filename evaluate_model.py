"""
Évaluation du modèle fine-tuné : matrice de confusion + rapport de classification.
À lancer après finetune_mobilenetv2.py.
"""

import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, classification_report
import seaborn as sns
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

MODEL_PATH = "model_mobilenetv2_signs.keras"
DATA_DIR_VAL = "data/val"
IMG_SIZE = (224, 224)
BATCH_SIZE = 32

with open("class_names.txt") as f:
    class_names = f.read().splitlines()

model = tf.keras.models.load_model(MODEL_PATH)

val_ds = tf.keras.utils.image_dataset_from_directory(
    DATA_DIR_VAL,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="categorical",
    shuffle=False,
)

y_true, y_pred = [], []
for images, labels in val_ds:
    images = preprocess_input(images)
    preds = model.predict(images, verbose=0)
    y_true.extend(np.argmax(labels.numpy(), axis=1))
    y_pred.extend(np.argmax(preds, axis=1))

# Rapport de classification (precision/recall/f1 par classe)
print(classification_report(y_true, y_pred, target_names=class_names))

# Matrice de confusion
cm = confusion_matrix(y_true, y_pred)
plt.figure(figsize=(10, 8))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=class_names, yticklabels=class_names)
plt.xlabel("Prédit")
plt.ylabel("Réel")
plt.title("Matrice de confusion - MobileNetV2")
plt.xticks(rotation=45, ha="right")
plt.tight_layout()
plt.savefig("matrice_confusion.png")
print("Matrice de confusion sauvegardée : matrice_confusion.png")
