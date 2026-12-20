"""
Fine-tuning MobileNetV2 pour la classification de panneaux de signalisation (GTSRB, sous-ensemble)

Structure de données attendue (déjà triée par classe) :
data/
  train/
    classe_stop/...
    classe_30/...
    ...
  val/
    classe_stop/...
    ...

Si ton dataset GTSRB n'est pas encore organisé ainsi, dis-le moi : je peux te fournir
un script de réorganisation à partir des CSV fournis par Kaggle.
"""

import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
import matplotlib.pyplot as plt

# ----------------------------
# 1. CONFIGURATION
# ----------------------------
IMG_SIZE = (224, 224)       # taille d'entrée attendue par MobileNetV2
BATCH_SIZE = 32
DATA_DIR_TRAIN = "data/train"
DATA_DIR_VAL = "data/val"
NUM_CLASSES = 12            # adapte selon ton nombre réel de classes
EPOCHS_HEAD = 8             # phase 1 : on entraîne seulement la tête
EPOCHS_FINE_TUNE = 10       # phase 2 : on dégèle une partie du réseau
MODEL_OUT = "model_mobilenetv2_signs.keras"

# ----------------------------
# 2. CHARGEMENT DES DONNÉES
# ----------------------------
train_ds = tf.keras.utils.image_dataset_from_directory(
    DATA_DIR_TRAIN,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="categorical",
)
val_ds = tf.keras.utils.image_dataset_from_directory(
    DATA_DIR_VAL,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="categorical",
)

class_names = train_ds.class_names
print("Classes détectées :", class_names)

# Augmentation de données (légère — les panneaux ne doivent pas être trop déformés)
data_augmentation = tf.keras.Sequential([
    layers.RandomRotation(0.05),
    layers.RandomZoom(0.1),
    layers.RandomBrightness(0.15),
    layers.RandomContrast(0.1),
])

# Prétraitement spécifique MobileNetV2 (normalisation [-1, 1])
def prepare(ds, training=False):
    ds = ds.map(lambda x, y: (preprocess_input(x), y), num_parallel_calls=tf.data.AUTOTUNE)
    if training:
        ds = ds.map(lambda x, y: (data_augmentation(x, training=True), y),
                    num_parallel_calls=tf.data.AUTOTUNE)
    return ds.prefetch(tf.data.AUTOTUNE)

train_ds = prepare(train_ds, training=True)
val_ds = prepare(val_ds, training=False)

# ----------------------------
# 3. CONSTRUCTION DU MODÈLE (Transfer Learning)
# ----------------------------
base_model = tf.keras.applications.MobileNetV2(
    input_shape=IMG_SIZE + (3,),
    include_top=False,
    weights="imagenet",
)
base_model.trainable = False  # on gèle d'abord tout le réseau pré-entraîné

inputs = tf.keras.Input(shape=IMG_SIZE + (3,))
x = base_model(inputs, training=False)
x = layers.GlobalAveragePooling2D()(x)
x = layers.Dropout(0.3)(x)
outputs = layers.Dense(NUM_CLASSES, activation="softmax")(x)
model = models.Model(inputs, outputs)

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
    loss="categorical_crossentropy",
    metrics=["accuracy"],
)

model.summary()

# ----------------------------
# 4. PHASE 1 : ENTRAÎNEMENT DE LA TÊTE SEULE
# ----------------------------
callbacks = [
    tf.keras.callbacks.EarlyStopping(patience=3, restore_best_weights=True),
    tf.keras.callbacks.ReduceLROnPlateau(factor=0.5, patience=2),
]

history_head = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS_HEAD,
    callbacks=callbacks,
)

# ----------------------------
# 5. PHASE 2 : FINE-TUNING (on dégèle les dernières couches)
# ----------------------------
base_model.trainable = True
# On ne dégèle que les ~30 dernières couches pour éviter l'overfitting
# et limiter le temps de calcul (important avec un délai court)
fine_tune_at = len(base_model.layers) - 30
for layer in base_model.layers[:fine_tune_at]:
    layer.trainable = False

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),  # LR très faible pour le fine-tuning
    loss="categorical_crossentropy",
    metrics=["accuracy"],
)

history_fine = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS_FINE_TUNE,
    callbacks=callbacks,
)

# ----------------------------
# 6. SAUVEGARDE DU MODÈLE
# ----------------------------
model.save(MODEL_OUT)
print(f"Modèle sauvegardé : {MODEL_OUT}")

# Sauvegarde des noms de classes (nécessaire pour l'interface)
with open("class_names.txt", "w") as f:
    f.write("\n".join(class_names))

# ----------------------------
# 7. COURBES D'APPRENTISSAGE (pour le rapport)
# ----------------------------
acc = history_head.history["accuracy"] + history_fine.history["accuracy"]
val_acc = history_head.history["val_accuracy"] + history_fine.history["val_accuracy"]

plt.figure(figsize=(8, 5))
plt.plot(acc, label="Train accuracy")
plt.plot(val_acc, label="Validation accuracy")
plt.axvline(x=EPOCHS_HEAD, color="gray", linestyle="--", label="Début fine-tuning")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()
plt.title("Courbe d'apprentissage - MobileNetV2 (Transfer Learning)")
plt.savefig("courbe_apprentissage.png")
print("Courbe sauvegardée : courbe_apprentissage.png")
