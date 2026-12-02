# ML_From_Disaster

Projet de *machine learning* inspiré de la compétition Kaggle **[Titanic - Machine Learning from Disaster](https://www.kaggle.com/competitions/titanic)**, dont les jeux de données sont issus de la même plateforme. L'objectif est de prédire la survie des passagers à partir de leurs caractéristiques démographiques, socio-économiques et d'embarquement.

## Structure du projet

```text
├── README.md
├── data/
│   ├── train.csv
│   ├── test.csv
│   ├── gender_submission.csv
│   └── my_first_submission.csv
├── notebooks/
│   ├── EDA/
│   ├── Preprocesing/
│   ├── Modeling/
│   └── script.py
└── models/
    ├── titanic_estimator_knn.pkl
    ├── titanic_estimator_rf.pkl
    ├── titanic_extractor.pkl
    ├── titanic_estimator.pkl
    ├── titanic_estimator_sgd.pkl
    └── titanic_preprocessor.pkl
