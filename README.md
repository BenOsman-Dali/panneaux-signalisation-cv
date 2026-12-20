# Reconnaissance de Panneaux de Signalisation — Transfer Learning (MobileNetV2)

## 1. Installation

```bash
pip install -r requirements.txt
```

## 2. Préparer les données

Organise ton dataset GTSRB (10-15 classes choisies) ainsi :

```
data/
  train/
    classe_stop/
    classe_30/
    classe_50/
    ...
  val/
    classe_stop/
    classe_30/
    ...
```

> Si tes images GTSRB sont fournies avec un fichier CSV (comme dans la version Kaggle
> "officielle") plutôt que déjà triées en dossiers, dis-le moi et je t'écris le script
> de tri automatique.

Astuce : garde ~80% des images en `train` et ~20% en `val`, par classe.

## 3. Entraîner (fine-tuning)

```bash
python finetune_mobilenetv2.py
```

Cela va :
1. Entraîner uniquement la tête du réseau (rapide, le MobileNetV2 pré-entraîné reste gelé)
2. Puis dégeler les ~30 dernières couches et affiner avec un taux d'apprentissage très faible
3. Sauvegarder `model_mobilenetv2_signs.keras`, `class_names.txt` et la courbe d'apprentissage

## 4. Évaluer

```bash
python evaluate_model.py
```

Génère la matrice de confusion et le rapport précision/rappel par classe — à mettre
directement dans ton rapport technique et tes slides.

## 5. Lancer l'interface

```bash
streamlit run app.py
```

## 6. Déployer (gratuit, en quelques minutes)

**Option recommandée : Streamlit Community Cloud**
1. Pousse ton projet (code + `model_mobilenetv2_signs.keras` + `class_names.txt`) sur un repo GitHub public
2. Va sur https://share.streamlit.io, connecte ton compte GitHub
3. Sélectionne le repo et le fichier `app.py` → déploiement automatique
4. Tu obtiens une URL publique à montrer le jour de la soutenance

⚠️ Limite : le repo + modèle doit rester sous ~1 Go. MobileNetV2 fine-tuné fait
normalement 10-20 Mo, donc largement compatible.

**Alternative : Hugging Face Spaces** (si tu veux éviter GitHub)
1. Crée un compte sur https://huggingface.co/spaces
2. Crée un nouveau Space, type "Streamlit"
3. Upload tes fichiers directement via l'interface web
4. Déploiement automatique, URL publique fournie

## Pourquoi MobileNetV2 plutôt que ResNet50/InceptionV3 ?

- Beaucoup plus rapide à fine-tuner (quelques minutes à quelques dizaines de minutes
  même sur CPU), ce qui est critique vu le délai de 1 à 3 semaines en solo.
- Modèle très léger (~14 Mo), donc facile à déployer sans contrainte d'infrastructure.
- Sur une tâche comme les panneaux routiers (formes et couleurs distinctives, peu
  d'ambiguïté visuelle fine), la perte de précision par rapport à ResNet50/InceptionV3
  est minime — le rapport coût/bénéfice est nettement en faveur de MobileNetV2.
- Argument à mettre dans ton rapport : "choix justifié par la contrainte de temps et
  de ressources, cohérent avec les objectifs du projet" (critère d'évaluation du
  barème).
