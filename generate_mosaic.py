"""
Génère une mosaïque de 12 vignettes (une image par classe) pour le rapport.
À lancer après avoir organisé les données avec organize_gtsrb.py.

Usage : python generate_mosaic.py
"""

import os
import matplotlib.pyplot as plt
from PIL import Image

DATA_DIR = "data/train"
OUT_FILE = "exemples_classes.png"

class_dirs = sorted(os.listdir(DATA_DIR))
n = len(class_dirs)

# Grille adaptée automatiquement (3 lignes x 4 colonnes pour 12 classes)
cols = 4
rows = (n + cols - 1) // cols

fig, axes = plt.subplots(rows, cols, figsize=(cols * 3, rows * 3))
axes = axes.flatten()

for i, class_name in enumerate(class_dirs):
    class_path = os.path.join(DATA_DIR, class_name)
    images = [f for f in os.listdir(class_path) if f.lower().endswith((".png", ".jpg", ".ppm"))]
    if not images:
        continue
    img = Image.open(os.path.join(class_path, images[0]))
    axes[i].imshow(img)
    axes[i].set_title(class_name, fontsize=10)
    axes[i].axis("off")

# Cache les axes vides s'il y en a
for j in range(len(class_dirs), len(axes)):
    axes[j].axis("off")

plt.tight_layout()
plt.savefig(OUT_FILE, dpi=150, bbox_inches="tight")
print(f"Mosaïque sauvegardée : {OUT_FILE}")
