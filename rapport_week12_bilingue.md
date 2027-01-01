# Rapport Week 12 — ANN, XGBoost, XAI et renforcement

## Version française

### 1. Objectif

Le travail du Week 12 compare un réseau de neurones artificiels (ANN) à XGBoost pour distinguer les tumeurs bénignes des tumeurs malignes. Une partie d’explicabilité (XAI), une analyse de robustesse au bruit et un agent de renforcement expérimental ont aussi été ajoutés.

Les résultats sont expérimentaux et ne constituent pas une validation clinique.

### 2. Données et protocole

Le jeu **Wisconsin Diagnostic Breast Cancer** contient 569 observations et 30 variables numériques. La cible est recodée ainsi : 0 = bénigne et 1 = maligne.

Les données sont séparées de manière stratifiée : 80 % pour l’apprentissage et 20 % pour le test final. Le test reste isolé jusqu’à l’évaluation. Pour l’ANN, `StandardScaler` est intégré dans le pipeline. Une validation croisée stratifiée et `GridSearchCV` servent à rechercher les meilleurs paramètres.

### 3. Modèles

- **ANN à cinq couches cachées** : architecture 30 → 64 → 32 → 16 → 8 → 4 → 1, activation `tanh`, arrêt anticipé et `alpha = 0,0001`.
- **XGBoost** : 300 arbres, profondeur maximale 2, `learning_rate = 0,03` et `subsample = 0,8`.

### 4. Résultats principaux

| Modèle | Accuracy | Precision | Rappel malin | Spécificité | F1 | ROC-AUC | Faux négatifs malins |
|---|---:|---:|---:|---:|---:|---:|---:|
| ANN | 94,74 % | 90,91 % | 95,24 % | 94,44 % | 93,02 % | 99,50 % | 2 |
| XGBoost | 97,37 % | 100,00 % | 92,86 % | 100,00 % | 96,30 % | 99,37 % | 3 |

XGBoost obtient la meilleure performance globale. Cependant, l’ANN détecte légèrement plus de tumeurs malignes : 40 cas sur 42 contre 39 cas sur 42 pour XGBoost. Dans un contexte médical, ce rappel doit être suivi avec attention, car un faux négatif peut être grave.

### 5. Explicabilité et robustesse

- **SHAP** mesure l’importance globale des variables pour XGBoost.
- **LIME** explique une prédiction individuelle.
- L’importance par permutation mesure l’effet de chaque variable sur les performances.
- Une analyse de robustesse étudie l’effet d’un bruit gaussien sur la précision.

### 6. Agent de renforcement

L’agent est un **contextual bandit à un seul pas**, et non un système médical autonome. Chaque épisode correspond à un patient de validation.

| Élément | Définition |
|---|---|
| Agent | Q-learning tabulaire avec politique ε-greedy. |
| Environnement | Patients de l’ensemble de validation. |
| État | Probabilité ANN, probabilité XGBoost et différence entre les deux, discrétisées en intervalles. |
| Actions | Choisir ANN ou XGBoost pour la décision finale. |
| Récompense | Vrai positif malin : +2 ; vrai négatif bénin : +1 ; faux positif : −1 ; faux négatif malin : −4. |
| Apprentissage | 60 épisodes, α = 0,20 et γ = 0, car chaque épisode ne contient qu’une décision. |
| Politique | Choisir l’action ayant la plus grande valeur Q pour l’état observé. |
| Évaluation | Test indépendant avec Accuracy, Precision, rappel malin et F1. |

La vérification a été répétée sur 10 essais, avec un nouveau découpage interne train/validation à chaque essai. Le jeu de test externe reste le même pour ANN, XGBoost et RL.

| Politique | Accuracy moyenne ± écart-type | Precision moyenne ± écart-type | Rappel malin moyen ± écart-type | F1 moyen ± écart-type |
|---|---:|---:|---:|---:|
| ANN | 94,12 % ± 4,20 % | 95,47 % ± 5,72 % | 88,57 % ± 10,21 % | 91,52 % ± 6,36 % |
| XGBoost | 96,93 % ± 0,46 % | 100,00 % ± 0,00 % | 91,67 % ± 1,25 % | 95,65 % ± 0,68 % |
| Agent RL | 95,88 % ± 3,20 % | 98,77 % ± 1,73 % | 90,00 % ± 9,04 % | 93,92 % ± 5,22 % |

Au total, 25 états inconnus ont été rencontrés sur les 10 essais. Ils sont traités explicitement par un fallback vers la meilleure action globale apprise sur la validation ; aucune décision inconnue n’est choisie arbitrairement. RL reste inférieur à XGBoost en moyenne, mais son comportement est maintenant vérifié sur des données non utilisées pour apprendre la politique.

### 7. Conclusion

XGBoost est le meilleur modèle selon les performances globales. L’ANN reste intéressant lorsque la priorité est de limiter les tumeurs malignes non détectées. L’agent RL propose une sélection adaptative, mais il doit être testé sur plusieurs partitions, des données externes et des cohortes indépendantes avant toute conclusion solide.

### 8. Figures et fichiers

Toutes les figures sont regroupées dans le dossier [photos_week12](photos_week12).

- [Comparaison Accuracy/Precision](photos_week12/week12_ann_xgboost_accuracy_precision.png)
- [Comparaison par classe](photos_week12/comparaison_classes_ann_xgboost.png)
- [Courbe ROC](photos_week12/courbe_roc_ann_xgboost.png)
- [Robustesse au bruit](photos_week12/week12_noise_robustness.png)
- [Importance SHAP](photos_week12/week12_shap_xgboost.png)
- [Explication LIME](photos_week12/week12_lime_xgboost.png)
- [Courbe d’apprentissage RL](photos_week12/week12_final_rl.png)
- [Stabilité du RL sur 10 essais](photos_week12/week12_rl_stability.png)
- [Notebook final — ML validation samedi 11.00h](ml%20validation%20samedi%2011.00h.ipynb)

---

## النسخة بالتونسي

### 1. شنوّة الهدف؟

في Week 12 قارنا بين موديل ANN وموديل XGBoost باش نميّزوا بين الورم الحميد والورم الخبيث. زدنا زادة شرح للنتائج باستعمال XAI، اختبار للمتانة قدّام الضجيج، وAgent RL تجريبي يختار الموديل الأنسب.

النتائج هاذي تجريبية وما تعوّضش validation clinique ولا تشخيص الطبيب.

### 2. الداتا وطريقة الخدمة

استعملنا Dataset متاع **Wisconsin Diagnostic Breast Cancer** فيها 569 حالة و30 خاصية رقمية. الصنف 0 يعني ورم حميد، والصنف 1 يعني ورم خبيث.

قسّمنا الداتا بطريقة stratified: 80% للتعلّم و20% للاختبار النهائي. test ما استعملناهوش في التعلّم. بالنسبة للـ ANN استعملنا `StandardScaler` داخل pipeline، واستعملنا cross-validation و`GridSearchCV` باش نلقاو الإعدادات الأفضل.

### 3. الموديلات والنتائج

- **ANN** فيه خمس طبقات مخفية: 64، 32، 16، 8 و4 neurones، مع `tanh` وearly stopping.
- **XGBoost** فيه 300 شجرة، العمق الأقصى 2، و`learning_rate = 0,03`.

| الموديل | Accuracy | Precision | Recall متاع الخبيث | F1 | الحالات الخبيثة اللي ما تكتشفتش |
|---|---:|---:|---:|---:|---:|
| ANN | 94,74 % | 90,91 % | 95,24 % | 93,02 % | 2 |
| XGBoost | 97,37 % | 100,00 % | 92,86 % | 96,30 % | 3 |

XGBoost هو الأحسن في الأداء العام. أما ANN كشف حالات خبيثة أكثر شوية: 40 من 42، مقابل 39 من 42 مع XGBoost. النقطة هاذي مهمّة خاطر في الطب ما نحبّوش نفوّتوا ورم خبيث.

### 4. Agent RL

الـ RL هنا هو **contextual bandit** بسيط: كل épisode تمثّل مريض واحد، والـ agent يختار بين ANN وXGBoost.

- **State**: probabilities متاع ANN وXGBoost والفرق بيناتهم.
- **Actions**: يختار ANN ولا XGBoost.
- **Reward**: +2 كي يكتشف ورم خبيث، +1 كي يعرّف ورم حميد، −1 للـ false positive، و−4 للـ false negative الخبيث.
- **Learning**: Q-learning مع ε-greedy، 60 épisodes، ونعطيو وزن أكبر لتفادي الحالات الخبيثة اللي ما تتكشفش.
- **Evaluation**: نقارنوا agent بالموديلات وحدهم على test مستقل.

عاودنا التجربة 10 مرات، وكل مرة عملنا تقسيم داخلي جديد بين train وvalidation، مع بقاء test الخارجي نفسه للموديلات الكل. المعدّل متاع F1 كان 91,52% للـ ANN، و95,65% لـ XGBoost، و93,92% للـ Agent RL. الـ XGBoost بقى الأكثر استقراراً والأحسن في الأداء العام.

لقينا 25 state مجهولة في مجموع التجارب الكل. الحالات هاذي ما تخلّاتش القرار عشوائي: استعملنا fallback يختار أحسن action عامة تعلّمها الـ agent من validation. هكّا ولّينا نثبتوا أن الـ RL يخدم على test ما استعملناهوش في التعلّم. النتيجة مازالت تجريبية وتستحق تجارب أكثر.

### 5. الخلاصة

إذا نحبّوا أفضل أداء عام، XGBoost هو الاختيار الأقوى. إذا الأولوية هي تقليل الحالات الخبيثة اللي ما تتكشفش، ANN ينجم يكون مفيد. النتائج باهية للتجربة، أما مازالت ما تنجمش تعوّض validation على مرضى جدد ولا رأي الطبيب.

الصور الكل موجودة في dossier [photos_week12](photos_week12)، والـ notebook النهائي هو [ml validation samedi 11.00h.ipynb](ml%20validation%20samedi%2011.00h.ipynb).
