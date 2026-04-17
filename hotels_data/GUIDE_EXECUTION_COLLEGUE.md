# Guide d'exécution du projet

Ce document explique comment relancer le projet sur un autre PC, étape par étape.

## 1. Objectif du projet

Le projet analyse les avis clients des hôtels et produit :

- un sentiment prédit pour chaque avis : positif, neutre, négatif
- des aspects détectés : room, service, breakfast, cleanliness, location, value, pool, restaurant
- des tableaux de synthèse par hôtel
- des graphiques pour l'analyse
- des modèles entraînés et versionnés

## 2. Prérequis

Avant de lancer le projet, il faut avoir :

- Python 3.13 installé
- le dossier du projet copié sur le PC
- les fichiers de données présents dans le dossier `hotels_data/`

Structure attendue :

- `sentiment_aspect_pipeline.py`
- `pipeline/`
- `tests/`
- `accor_hotels_reviews_processed/`
- `the_40_accor_hotels_with_facilities.csv`

## 3. Installation des dépendances

Ouvre PowerShell dans le dossier du projet, puis exécute :

```powershell
Set-Location d:/hotels_data/hotels_data
C:/Users/PC/AppData/Local/Programs/Python/Python313/python.exe -m pip install -r requirements.txt
```

Si le fichier `requirements.txt` n'est pas utilisé, installe manuellement :

```powershell
C:/Users/PC/AppData/Local/Programs/Python/Python313/python.exe -m pip install pandas numpy scikit-learn matplotlib joblib
```

## 4. Lancer le projet

Pour exécuter tout le pipeline :

```powershell
Set-Location d:/hotels_data/hotels_data
C:/Users/PC/AppData/Local/Programs/Python/Python313/python.exe sentiment_aspect_pipeline.py --output-dir outputs
```

Cette commande va :

1. charger les avis JSON
2. nettoyer le texte
3. entraîner le modèle de sentiment
4. entraîner le modèle d'aspect
5. générer les prédictions
6. créer les résumés par hôtel
7. sauvegarder les résultats dans `outputs/`

## 5. Lancer les tests

Pour vérifier que tout fonctionne :

```powershell
Set-Location d:/hotels_data/hotels_data
C:/Users/PC/AppData/Local/Programs/Python/Python313/python.exe -m unittest discover -s tests -p "test_*.py"
```

## 6. Ouvrir les notebooks

Deux notebooks existent :

- `review_exploration.ipynb` : exploration des données, graphiques, analyse des résultats
- `delivery_pitch_en.ipynb` : version anglaise de présentation

## 7. Fichiers générés après exécution

Après un run réussi, on doit trouver :

- `outputs/reviews_cleaned.csv`
- `outputs/review_predictions.csv`
- `outputs/hotel_summary.csv`
- `outputs/metrics.json`
- `outputs/models/latest.json`
- `outputs/models/<version>/sentiment_pipeline.joblib`
- `outputs/models/<version>/aspect_pipeline.joblib`
- `outputs/annotations/aspect_ground_truth_template.csv`

## 8. Vérification rapide

Si tout a bien marché, la commande de lancement affiche en général :

- nombre d'avis traités
- meilleur modèle
- F1 pondéré
- dossier de sortie utilisé

## 9. Problèmes fréquents

### a. Module manquant

Si PowerShell affiche une erreur du type `ModuleNotFoundError`, réinstalle les dépendances avec la commande d'installation.

### b. Mauvais chemin

Vérifie que tu es bien dans :

```powershell
D:\hotels_data\hotels_data
```

### c. Fichiers de données absents

Le projet ne peut pas tourner sans :

- `accor_hotels_reviews_processed/`
- `the_40_accor_hotels_with_facilities.csv`

## 10. Résumé court à envoyer à un collègue

```text
1. Ouvre PowerShell dans d:/hotels_data/hotels_data
2. Installe les dépendances avec python -m pip install -r requirements.txt
3. Lance python sentiment_aspect_pipeline.py --output-dir outputs
4. Ouvre review_exploration.ipynb pour voir les graphiques
5. Lance les tests avec python -m unittest discover -s tests -p "test_*.py"
```
