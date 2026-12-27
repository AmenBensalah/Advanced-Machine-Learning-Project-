# Classification du cancer du sein : ANN à quatre couches et XGBoost

## Objectif

Cette étude compare un réseau de neurones artificiels (ANN) à quatre couches cachées et XGBoost sur le jeu Wisconsin Diagnostic Breast Cancer. La classe positive 1 correspond à une tumeur maligne. Les résultats sont expérimentaux et ne constituent pas une validation clinique.

## Données et protocole

Le jeu contient 569 observations et 30 variables numériques. Une séparation stratifiée réserve 20 % des données au test final. La standardisation est incluse dans le pipeline ANN et est apprise uniquement sur les données d'entraînement de chaque pli.

## Modèles comparés

- **ANN à quatre couches cachées** : architectures testées 30 → 64 → 32 → 16 → 8 → 1 et 30 → 32 → 16 → 8 → 4 → 1, avec les activations ReLU et tanh.
- **XGBoost** : ensemble d'arbres entraînés successivement, avec recherche de la profondeur, du sous-échantillonnage et de la régularisation.

La meilleure architecture ANN obtenue est **30 → 64 → 32 → 16 → 8 → 1**, avec l'activation tanh et alpha = 0,0001. Elle possède donc quatre couches cachées.

## Résultats

| Modèle | F1 moyen en validation croisée | Accuracy test | Sensibilité | Spécificité | F1 test | ROC-AUC | Faux négatifs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ANN (4 couches) | 94,63 % ± 2,63 % | 98,25 % | 95,24 % | 100 % | 97,56 % | 99,74 % | 2 |
| XGBoost | 96,43 % ± 1,20 % | 98,25 % | 95,24 % | 100 % | 97,56 % | 99,44 % | 2 |

Les deux modèles ont obtenu les mêmes scores de classification sur ce test. L'ANN présente une AUC légèrement supérieure, tandis que XGBoost obtient le meilleur F1 moyen en validation croisée.

## Explicabilité et graphiques

L'importance par permutation mesure la baisse du F1 lorsque chaque variable est mélangée. Les graphiques produits sont : courbe d'apprentissage de l'ANN, matrices de confusion, courbes ROC et importances XAI pour les deux modèles.

## Architecture ANN

L'ANN est un perceptron multicouche dense : 30 variables d'entrée, puis quatre couches cachées de 64, 32, 16 et 8 neurones, et enfin une sortie binaire. Les couches cachées utilisent tanh. `StandardScaler` standardise les variables avant l'apprentissage et l'arrêt anticipé limite le surapprentissage.

## Limites

Les résultats reposent sur une seule séparation entraînement/test et sur un petit jeu de données. Il faudrait répéter l'expérience avec plusieurs partitions et utiliser des données externes avant toute conclusion robuste ou clinique.

## Présentation courte

J'ai comparé un ANN à quatre couches cachées et XGBoost sur le jeu Wisconsin Diagnostic Breast Cancer. Les deux modèles atteignent une accuracy de 98,25 % et un F1 de 97,56 % sur le test. L'ANN utilise l'architecture 30–64–32–16–8–1, sélectionnée par validation croisée stratifiée.
