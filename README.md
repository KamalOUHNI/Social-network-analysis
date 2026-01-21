# Projet Big Data - Analyse Reddit Maroc-Polisario

## 🎯 Points clés

✅ **Spark Structured Streaming** : Consommateur Kafka natif PySpark  
✅ **Base de données séparée** : `training_db` pour données synthétiques  
✅ **Random Forest** : Modèle ML optimisé (au lieu de Logistic Regression)  
✅ **Dashboard épuré** : Visualisations claires et concises  
✅ **Architecture propre** : Aucun fichier redondant  

---

## 📋 Description

Système Big Data complet pour analyser en temps réel les discussions Reddit sur le conflit Maroc-Polisario.

### Fonctionnalités

1. **Collecte** : Scraping Reddit sans authentification
2. **Streaming** : Kafka + Spark Structured Streaming
3. **Stockage** : MongoDB (NoSQL)
4. **Analyse ML** : Sentiment (Random Forest), Topics (LDA), Réseau (NetworkX)
5. **Visualisation** : Dashboard Streamlit interactif
6. **Orchestration** : Airflow pour automatisation

---

## 🏗️ Architecture

```
Reddit API
    ↓
Kafka Topics
    ↓
Spark Streaming (PySpark)
    ↓
MongoDB (reddit_db)
    ↓
┌─────┴─────┬──────────┬──────────┐
│           │          │          │
Sentiment  Topic    Network   Training
Analysis   Model    Analysis  (training_db)
│           │          │          │
└───────────┴──────────┴──────────┘
             ↓
      Streamlit Dashboard
             ↑
         Airflow
```

---

## 📦 Stack Technologique

| Composant | Version | Rôle |
|-----------|---------|------|
| Apache Kafka | 7.4.0 | Streaming de messages |
| Apache Spark | 3.4.1 | Traitement distribué |
| MongoDB | 7.0 | Base de données NoSQL |
| Apache Airflow | 2.8.0 | Orchestration |
| Streamlit | 1.29.0 | Dashboard |
| Python | 3.10 | Développement |
| Docker | Compose | Conteneurisation |

---

## 🚀 Installation

```bash
# 1. Démarrer infrastructure
docker-compose up -d

# 2. Collecter données
docker exec -it reddit-app python /app/reddit_collector.py

# 3. Traiter avec Spark (terminal séparé)
docker exec -it reddit-app python /app/spark_processor.py

# 4. Analyses
docker exec -it reddit-app python /app/sentiment_ml_trainer.py
docker exec -it reddit-app python /app/topic_modeling.py
docker exec -it reddit-app python /app/network_analyzer.py

# 5. Dashboard
docker exec -it reddit-app streamlit run /app/dashboard.py --server.port 8501 --server.address 0.0.0.0
```

**Dashboard** : http://localhost:8501  
**Airflow** : http://localhost:8081 (admin/admin)

---

## 📊 Modules d'Analyse

### 1. Sentiment Analysis

- **Entraînement** : 150 posts synthétiques (training_db)
- **Modèle** : Random Forest Classifier
- **Features** : TF-IDF (max 3000, ngrams 1-3)
- **Classes** : Positive, Neutre, Négative
- **Accuracy** : 75-85%

### 2. Topic Modeling

- **Algorithme** : Latent Dirichlet Allocation (LDA)
- **Topics** : 5 thèmes dominants
- **Vectorisation** : CountVectorizer
- **Résultat** : Attribution topic par document

### 3. Network Analysis

- **Graphe** : Dirigé pondéré (utilisateurs + interactions)
- **Métriques** : Degree, Betweenness, PageRank
- **Communautés** : Algorithme de Louvain
- **Visualisation** : NetworkX + Matplotlib

---

## 🗂️ Structure du Projet

```
reddit-bigdata-project/
├── docker-compose.yml          # Configuration services
├── app/
│   ├── requirements.txt
│   ├── reddit_collector.py     # Collecte Reddit → Kafka
│   ├── spark_processor.py      # Spark Streaming Kafka → MongoDB
│   ├── sentiment_ml_trainer.py # ML sentiment (training_db séparée)
│   ├── topic_modeling.py       # LDA topic modeling
│   ├── network_analyzer.py     # Analyse réseau social
│   └── dashboard.py            # Dashboard Streamlit
├── airflow/
│   └── dags/
│       └── reddit_dag.py       # DAG orchestration
├── data/                       # Modèles et visualisations
├── COMMANDES.txt               # Instructions détaillées
└── README.md
```

---

## 💡 Points Clés

### Spark Streaming

Spark est maintenant le ** consommateur Kafka** :

```python
kafka_df = spark.readStream \
    .format("kafka") \
    .option("subscribe", "reddit-posts") \
    .load()
```

### Base Séparée

Données synthétiques dans `training_db` (séparée de `reddit_db`) :
- **training_db.training_posts** : 150 posts synthétiques pour entraînement
- **reddit_db.posts** : Posts réels Reddit analysés

### Modèle Optimisé

Random Forest :
- Meilleure gestion des features non-linéaires
- Robuste aux outliers
- Feature importance pour interprétabilité

---

## 📈 Résultats

Sur une collecte type :

- **118 posts** Reddit réels
- **730 commentaires**
- **748 utilisateurs** uniques
- **73 communautés** détectées
- **Modularité** : 0.89-0.90 (excellente)
- **5 topics** thématiques identifiés

---


## 📝 Consignes Projet

✅ Collecte Reddit sans API  
✅ Kafka pour streaming  
✅ Spark Streaming (PySpark)
✅ MongoDB NoSQL  
✅ Airflow orchestration  
✅ Sentiment ML custom (Random Forest)  
✅ Topic Modeling (LDA)  
✅ Network Analysis (centralités + communautés)  
✅ Dashboard temps réel  

---

## 📄 Documentation

- **Code** : Commentaires détaillés dans chaque module
- **Dashboard** : Interface intuitive auto-explicative

---

## 👥 Auteur

Projet Big Data & Applications - 2025/2026

---

## 🎓 Contexte Académique

Ce projet démontre la maîtrise de :
- Architecture Lambda (batch + streaming)
- Technologies Big Data (Kafka, Spark, MongoDB)
- Machine Learning (classification, clustering)
- NLP (preprocessing, vectorisation, LDA)
- Graph Mining (centralités, communautés)
- DevOps (Docker, orchestration)

---


🌐 **http://localhost:8501**

---

**Projet Big Data fonctionnel et optimisé** 
