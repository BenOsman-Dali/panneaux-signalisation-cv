"""
Organise un sous-ensemble de GTSRB en structure data/train/<classe> et data/val/<classe>,
prête pour finetune_mobilenetv2.py.

Usage : python organize_gtsrb.py /chemin/vers/GTSRB
"""

import os
import sys
import random
import shutil

random.seed(42)  # pour reproductibilité

# ----------------------------
# 1. CHOISIS TES CLASSES ICI (12 proposées, adapte selon ton besoin)
# ----------------------------
SELECTED_CLASSES = {
    14: "stop",
    13: "cedez_passage",
    1:  "limite_30",
    2:  "limite_50",
    4:  "limite_70",
    7:  "limite_100",
    17: "sens_interdit",
    12: "route_prioritaire",
    18: "danger_general",
    25: "travaux",
    28: "passage_enfants",
    40: "rond_point",
}

VAL_SPLIT = 0.2  # 20% des images en validation

def main(gtsrb_root, out_dir="data"):
    train_dir = os.path.join(gtsrb_root, "Train")
    if not os.path.isdir(train_dir):
        print(f"Dossier introuvable : {train_dir}")
        return

    for class_id, class_name in SELECTED_CLASSES.items():
        src_dir = os.path.join(train_dir, str(class_id))
        if not os.path.isdir(src_dir):
            print(f"⚠️ Classe {class_id} introuvable, ignorée.")
            continue

        images = [f for f in os.listdir(src_dir)
                  if f.lower().endswith((".png", ".jpg", ".ppm"))]
        random.shuffle(images)

        n_val = int(len(images) * VAL_SPLIT)
        val_images = images[:n_val]
        train_images = images[n_val:]

        train_dest = os.path.join(out_dir, "train", class_name)
        val_dest = os.path.join(out_dir, "val", class_name)
        os.makedirs(train_dest, exist_ok=True)
        os.makedirs(val_dest, exist_ok=True)

        for img in train_images:
            shutil.copy(os.path.join(src_dir, img), os.path.join(train_dest, img))
        for img in val_images:
            shutil.copy(os.path.join(src_dir, img), os.path.join(val_dest, img))

        print(f"✅ Classe {class_id} ({class_name}) : "
              f"{len(train_images)} train, {len(val_images)} val")

    print(f"\nTerminé. Structure créée dans : {os.path.abspath(out_dir)}")
    print(f"Nombre de classes : {len(SELECTED_CLASSES)}")
    print("→ Pense à mettre à jour NUM_CLASSES dans finetune_mobilenetv2.py")


if __name__ == "__main__":
    root = sys.argv[1] if len(sys.argv) > 1 else "."
    main(root)
