"""
Entraînement modèle ML de sentiment sur données synthétiques
Base de données séparée : training_db
Modèle : Random Forest Classifier
"""

from pymongo import MongoClient
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix
from imblearn.over_sampling import SMOTE
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
import pickle
import re
import logging
import random

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Télécharger ressources NLTK
try:
    nltk.data.find('tokenizers/punkt')
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('punkt', quiet=True)
    nltk.download('stopwords', quiet=True)


class SentimentMLTrainer:
    def __init__(self):
        self.client = MongoClient('mongodb://mongodb:27017/')
        
        # Base SÉPARÉE pour training
        self.training_db = self.client['training_db']
        # Base pour données réelles
        self.reddit_db = self.client['reddit_db']
        
        self.vectorizer = TfidfVectorizer(
            max_features=3000,
            ngram_range=(1, 3),
            min_df=2,
            max_df=0.8,
            sublinear_tf=True
        )
        
        self.model = None
        self.stop_words = set(stopwords.words('english'))
        
        logger.info("✅ SentimentMLTrainer initialisé")
    
    def create_synthetic_training_data(self):
        """Créer données synthétiques équilibrées pour entraînement"""
        logger.info("🔨 Création de données synthétiques d'entraînement")
        
        # Nettoyer collection
        self.training_db.training_posts.delete_many({})
        
        # NEUTRES (70% = 105 exemples)
        neutral_templates = [
            "Western Sahara is located in northwestern Africa",
            "The territory has been disputed since {year}",
            "UN peacekeeping mission MINURSO operates in the region",
            "Several countries maintain different diplomatic positions",
            "The area contains significant phosphate deposits",
            "Multiple stakeholders are involved in negotiations",
            "Historical context dates back to decolonization",
            "International law perspectives vary on the matter",
            "The region's status remains subject to discussion",
            "Geographic features include desert and coastal areas",
            "Population estimates vary across different sources",
            "The conflict involves territorial sovereignty questions",
            "Diplomatic initiatives continue at UN level",
            "Both parties present arguments based on different principles",
            "Economic aspects include fishing and mineral resources",
            "Security concerns persist in certain areas",
            "Multiple resolutions have addressed the situation",
            "Regional stability considerations affect neighboring states",
            "Climate is characterized by arid desert conditions",
            "Transportation infrastructure varies across the territory",
            "Cultural heritage reflects diverse historical influences",
        ]
        
        neutral_texts = []
        for i in range(105):
            template = random.choice(neutral_templates)
            text = template.format(
                year=random.choice([1975, 1976, 1991]),
                country=random.choice(['Morocco', 'Spain', 'Algeria'])
            )
            neutral_texts.append(text)
        
        # POSITIFS (20% = 30 exemples)
        positive_templates = [
            "Morocco's development projects bring progress to the region",
            "Infrastructure improvements benefit local communities significantly",
            "Economic growth creates new opportunities in southern provinces",
            "Morocco's autonomy plan receives growing international support",
            "Investment in renewable energy shows positive results",
            "Development programs improve quality of life considerably",
            "Diplomatic efforts contribute to regional stability",
            "Morocco's commitment to development is clearly demonstrated",
            "Modernization initiatives enhance infrastructure substantially",
            "Successful integration of services improves accessibility",
            "Morocco brings effective administrative governance",
            "Economic indicators show positive trends in region",
            "International recognition grows for territorial integrity",
            "Development strategy creates sustainable employment",
            "Morocco's vision promotes inclusive regional growth",
        ]
        
        positive_texts = []
        for i in range(30):
            positive_texts.append(random.choice(positive_templates))
        
        # NÉGATIFS (10% = 15 exemples)
        negative_templates = [
            "Polisario Front continues to claim sovereignty over territory",
            "Ongoing conflict affects regional security negatively",
            "Algeria supports Polisario in territorial dispute",
            "Humanitarian concerns persist in refugee camps",
            "Disagreement remains on key territorial issues",
            "Polisario rejects Morocco's proposals firmly",
            "Tensions occasionally rise along buffer zones",
            "International community remains divided on status",
            "Polisario demands full independence from Morocco",
            "Conflict resolution remains elusive despite efforts",
            "Disagreements continue at diplomatic level",
            "Polisario criticizes Morocco's administration",
            "Algeria-Morocco tensions affect regional cooperation",
            "Disputed territory status creates ongoing challenges",
            "Polisario maintains camps in neighboring Algeria",
        ]
        
        negative_texts = []
        for i in range(15):
            negative_texts.append(random.choice(negative_templates))
        
        # Créer documents training
        training_docs = []
        
        for text in neutral_texts:
            training_docs.append({
                'text': text,
                'label': 'neutral',
                'score': random.randint(-2, 12),
                'source': 'synthetic'
            })
        
        for text in positive_texts:
            training_docs.append({
                'text': text,
                'label': 'positive',
                'score': random.randint(10, 60),
                'source': 'synthetic'
            })
        
        for text in negative_texts:
            training_docs.append({
                'text': text,
                'label': 'negative',
                'score': random.randint(-15, 3),
                'source': 'synthetic'
            })
        
        # Insérer dans base training
        self.training_db.training_posts.insert_many(training_docs)
        
        logger.info(f"✅ {len(training_docs)} exemples synthétiques créés")
        logger.info(f"   - Neutres: {len(neutral_texts)} (70%)")
        logger.info(f"   - Positifs: {len(positive_texts)} (20%)")
        logger.info(f"   - Négatifs: {len(negative_texts)} (10%)")
        
        return len(training_docs)
    
    def preprocess_text(self, text):
        """Prétraitement avancé du texte"""
        if not text or pd.isna(text):
            return ""
        
        text = str(text).lower()
        text = re.sub(r'http\S+|www\S+|https\S+', '', text)
        text = re.sub(r'@\w+|#\w+', '', text)
        text = re.sub(r'[^a-zA-Z\s]', ' ', text)
        text = re.sub(r'\s+', ' ', text).strip()
        
        tokens = word_tokenize(text)
        tokens = [w for w in tokens if w not in self.stop_words and len(w) > 2]
        
        return ' '.join(tokens)
    
    def train_model(self):
        """Entraîner Random Forest sur données synthétiques"""
        logger.info("🎓 Entraînement du modèle Random Forest")
        
        # Charger données training
        training_data = list(self.training_db.training_posts.find())
        
        if len(training_data) < 50:
            logger.error("Pas assez de données d'entraînement")
            return False
        
        df = pd.DataFrame(training_data)
        logger.info(f"📊 Données: {len(df)} exemples")
        logger.info(f"📊 Distribution: {df['label'].value_counts().to_dict()}")
        
        # Prétraiter
        df['processed'] = df['text'].apply(self.preprocess_text)
        df = df[df['processed'].str.len() > 0]  # Supprimer vides
        
        # Features et labels
        X = df['processed']
        y = df['label']
        
        # Split stratifié
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.25, random_state=42, stratify=y
        )
        
        # Vectorisation TF-IDF
        logger.info("📝 Vectorisation TF-IDF...")
        X_train_vec = self.vectorizer.fit_transform(X_train)
        X_test_vec = self.vectorizer.transform(X_test)
        
        # SMOTE pour équilibrage (si nécessaire)
        try:
            smote = SMOTE(random_state=42, k_neighbors=2)
            X_train_balanced, y_train_balanced = smote.fit_resample(X_train_vec, y_train)
            logger.info("✅ SMOTE appliqué pour équilibrage")
        except:
            X_train_balanced, y_train_balanced = X_train_vec, y_train
            logger.info("⚠️  SMOTE non appliqué (classes déjà équilibrées)")
        
        # Entraîner Random Forest
        logger.info("🌲 Entraînement Random Forest...")
        self.model = RandomForestClassifier(
            n_estimators=100,
            max_depth=20,
            min_samples_split=5,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1,
            class_weight='balanced'
        )
        
        self.model.fit(X_train_balanced, y_train_balanced)
        
        # Évaluation
        y_pred = self.model.predict(X_test_vec)
        accuracy = accuracy_score(y_test, y_pred)
        
        logger.info(f"✅ Accuracy: {accuracy:.3f}")
        logger.info("\n📊 Classification Report:")
        print(classification_report(y_test, y_pred))
        
        logger.info("\n📊 Confusion Matrix:")
        print(confusion_matrix(y_test, y_pred))
        
        # Feature importance (top 10)
        feature_names = self.vectorizer.get_feature_names_out()
        importances = self.model.feature_importances_
        indices = np.argsort(importances)[-10:]
        
        logger.info("\n🔝 Top 10 features importantes:")
        for idx in indices[::-1]:
            logger.info(f"   {feature_names[idx]}: {importances[idx]:.4f}")
        
        # Sauvegarder
        self.save_model()
        
        return True
    
    def save_model(self):
        """Sauvegarder modèle et vectorizer"""
        with open('/app/data/rf_sentiment_model.pkl', 'wb') as f:
            pickle.dump(self.model, f)
        
        with open('/app/data/tfidf_vectorizer.pkl', 'wb') as f:
            pickle.dump(self.vectorizer, f)
        
        logger.info("💾 Modèle et vectorizer sauvegardés")
    
    def load_model(self):
        """Charger modèle sauvegardé"""
        try:
            with open('/app/data/rf_sentiment_model.pkl', 'rb') as f:
                self.model = pickle.load(f)
            
            with open('/app/data/tfidf_vectorizer.pkl', 'rb') as f:
                self.vectorizer = pickle.load(f)
            
            logger.info("✅ Modèle chargé depuis fichier")
            return True
        except FileNotFoundError:
            logger.warning("⚠️  Modèle non trouvé")
            return False
    
    def predict_sentiment(self, text):
        """Prédire sentiment d'un texte"""
        if not self.model:
            return 'neutral'
        
        processed = self.preprocess_text(text)
        if not processed:
            return 'neutral'
        
        vec = self.vectorizer.transform([processed])
        prediction = self.model.predict(vec)[0]
        
        return prediction
    
    def analyze_reddit_data(self):
        """Analyser les posts RÉELS Reddit avec modèle entraîné"""
        logger.info("🔍 Analyse des données Reddit réelles")
        
        # Charger ou entraîner modèle
        if not self.load_model():
            logger.info("Modèle non trouvé, entraînement...")
            if not self.train_model():
                logger.error("Échec entraînement")
                return
        
        # Analyser posts réels
        posts = self.reddit_db.posts.find()
        posts_updated = 0
        
        for post in posts:
            text = f"{post.get('title', '')} {post.get('text', '')}"
            
            if text.strip():
                sentiment = self.predict_sentiment(text)
                
                self.reddit_db.posts.update_one(
                    {'_id': post['_id']},
                    {'$set': {'sentiment_ml': sentiment}}
                )
                posts_updated += 1
        
        # Analyser commentaires réels
        comments = self.reddit_db.comments.find()
        comments_updated = 0
        
        for comment in comments:
            text = comment.get('text', '')
            
            if text.strip():
                sentiment = self.predict_sentiment(text)
                
                self.reddit_db.comments.update_one(
                    {'_id': comment['_id']},
                    {'$set': {'sentiment_ml': sentiment}}
                )
                comments_updated += 1
        
        logger.info(f"✅ Analyse terminée:")
        logger.info(f"   - Posts analysés: {posts_updated}")
        logger.info(f"   - Commentaires analysés: {comments_updated}")


if __name__ == "__main__":
    trainer = SentimentMLTrainer()
    
    # 1. Créer données synthétiques dans training_db
    trainer.create_synthetic_training_data()
    
    # 2. Entraîner modèle sur données synthétiques
    trainer.train_model()
    
    # 3. Analyser données réelles Reddit dans reddit_db
    trainer.analyze_reddit_data()
