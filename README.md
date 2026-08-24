# Modèl IA - Détection d'Anomalies dans les Transactions Bancaires 

## 📌 Contexte du Projet
Ce projet s'inscrit dans un contexte bancaire visant à renforcer la détection automatique des transactions suspectes ou frauduleuses. À partir d'un jeu de données non étiqueté (*unsupervised learning*) contenant 2 000 transactions (paiements quotidiens, achats en ligne, virements professionnels), l'objectif est de découvrir les comportements atypiques sans connaissance préalable des fraudes.

L'approche repose sur l'algorithme de clustering **DBSCAN** (Density-Based Spatial Clustering of Applications with Noise), capable d'identifier automatiquement des clusters de transactions normales et de classifier le "bruit" comme des anomalies (représentées par le label `-1`).

## 🛠️ Architecture du Projet
.
├── algo/
│   └── fraude.joblib                 # StandardScaler entraîné sur les données
├── dataset/
│   └── projet_transaction.csv        # Données brutes de transactions bancaires
├── model/
│   └── model_fraude.joblib           # Modèle entraîné et exporté
├── Interface_Du_Model.py             # Application interactive Web (Streamlit)
├── Model.ipynb                       # Notebook d'EDA, nettoyage, scaling et création du modèle
├── Test_Du_Model.ipynb               # Notebook d'évaluation/test du modèle sur des prédictions
├── requirements.txt                  # Liste des dépendances Python requises
└── .gitignore                        # Fichiers et environnements virtuels ignorés

