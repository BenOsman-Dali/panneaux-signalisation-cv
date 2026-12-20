"""
Compte le nombre d'images par classe dans le dossier Train/ de GTSRB,
pour t'aider à choisir tes 10-15 classes.

Usage : python count_classes.py /chemin/vers/GTSRB
"""

import os
import sys

# Mapping officiel ClassId -> nom lisible (GTSRB, 43 classes)
GTSRB_CLASS_NAMES = {
    0: "limite_20", 1: "limite_30", 2: "limite_50", 3: "limite_60",
    4: "limite_70", 5: "limite_80", 6: "fin_limite_80", 7: "limite_100",
    8: "limite_120", 9: "interdiction_depasser", 10: "interdiction_depasser_poids_lourds",
    11: "intersection_priorite", 12: "route_prioritaire", 13: "cedez_passage",
    14: "stop", 15: "circulation_interdite", 16: "interdit_poids_lourds",
    17: "sens_interdit", 18: "danger_general", 19: "virage_gauche",
    20: "virage_droite", 21: "double_virage", 22: "route_cahoteuse",
    23: "route_glissante", 24: "retrecissement_droite", 25: "travaux",
    26: "feux_tricolores", 27: "pietons", 28: "passage_enfants",
    29: "passage_cyclistes", 30: "neige_verglas", 31: "passage_animaux",
    32: "fin_limites", 33: "tourner_droite", 34: "tourner_gauche",
    35: "tout_droit", 36: "tout_droit_ou_droite", 37: "tout_droit_ou_gauche",
    38: "serrer_droite", 39: "serrer_gauche", 40: "rond_point",
    41: "fin_interdiction_depasser", 42: "fin_interdiction_depasser_pl",
}

def main(gtsrb_root):
    train_dir = os.path.join(gtsrb_root, "Train")
    if not os.path.isdir(train_dir):
        print(f"Dossier introuvable : {train_dir}")
        print("Vérifie le chemin exact (parfois c'est Train/Train/ selon le zip).")
        return

    counts = []
    for class_id in sorted(os.listdir(train_dir), key=lambda x: int(x) if x.isdigit() else -1):
        class_path = os.path.join(train_dir, class_id)
        if os.path.isdir(class_path) and class_id.isdigit():
            n_images = len([f for f in os.listdir(class_path)
                             if f.lower().endswith((".png", ".jpg", ".ppm"))])
            name = GTSRB_CLASS_NAMES.get(int(class_id), "?")
            counts.append((int(class_id), name, n_images))

    print(f"{'ID':>3} | {'Nom':<28} | Nombre d'images")
    print("-" * 50)
    for class_id, name, n in counts:
        print(f"{class_id:>3} | {name:<28} | {n}")

    print(f"\nTotal classes trouvées : {len(counts)}")
    print(f"Moyenne d'images/classe : {sum(c[2] for c in counts) / len(counts):.0f}")


if __name__ == "__main__":
    root = sys.argv[1] if len(sys.argv) > 1 else "."
    main(root)
