"""
Trouve et sauvegarde une image mal classée par le modèle, avec la classe réelle
et la classe prédite affichées, pour illustrer une confusion dans le rapport.

Usage : python generate_error_example.py
"""

import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

MODEL_PATH = "model_mobilenetv2_signs.keras"
DATA_DIR_VAL = "data/val"
IMG_SIZE = (224, 224)
OUT_FILE = "exemple_erreur.png"

# Cible une confusion précise, identifiée dans la matrice de confusion
# (change ces valeurs si tu veux illustrer une autre confusion)
TARGET_TRUE_CLASS = "limite_50"
TARGET_PRED_CLASS = "limite_70"

with open("class_names.txt") as f:
    class_names = f.read().splitlines()

model = tf.keras.models.load_model(MODEL_PATH)

val_ds = tf.keras.utils.image_dataset_from_directory(
    DATA_DIR_VAL,
    image_size=IMG_SIZE,
    batch_size=32,
    label_mode="categorical",
    shuffle=False,
)

found = False
for images, labels in val_ds:
    preds = model.predict(preprocess_input(images.numpy()), verbose=0)
    y_true = np.argmax(labels.numpy(), axis=1)
    y_pred = np.argmax(preds, axis=1)

    for i in range(len(images)):
        true_name = class_names[y_true[i]]
        pred_name = class_names[y_pred[i]]
        if true_name != pred_name:
            # Priorité à la confusion ciblée, sinon on garde la première erreur trouvée
            if true_name == TARGET_TRUE_CLASS and pred_name == TARGET_PRED_CLASS:
                chosen_img, chosen_true, chosen_pred = images[i].numpy().astype("uint8"), true_name, pred_name
                found = True
                break
            elif not found:
                chosen_img, chosen_true, chosen_pred = images[i].numpy().astype("uint8"), true_name, pred_name
    if found:
        break

plt.figure(figsize=(4, 4))
plt.imshow(chosen_img)
plt.axis("off")
plt.title(f"Réel : {chosen_true}\nPrédit : {chosen_pred}", fontsize=12, color="red")
plt.tight_layout()
plt.savefig(OUT_FILE, dpi=150, bbox_inches="tight")
print(f"Exemple d'erreur sauvegardé : {OUT_FILE}")
print(f"Réel : {chosen_true} | Prédit : {chosen_pred}")
