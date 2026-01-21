"""
Topic Modeling avec LDA pour extraction thèmes dominants
"""

import pandas as pd
from pymongo import MongoClient
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.decomposition import LatentDirichletAllocation
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
import re
import pickle
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

try:
    nltk.data.find('tokenizers/punkt')
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('punkt', quiet=True)
    nltk.download('stopwords', quiet=True)


class TopicModeling:
    def __init__(self, n_topics=5, mongodb_uri='mongodb://mongodb:27017/'):
        self.client = MongoClient(mongodb_uri)
        self.db = self.client['reddit_db']
        self.n_topics = n_topics
        
        self.vectorizer = CountVectorizer(
            max_features=800,
            max_df=0.7,
            min_df=3,
            stop_words='english',
            ngram_range=(1, 2)
        )
        
        self.lda_model = LatentDirichletAllocation(
            n_components=n_topics,
            random_state=42,
            max_iter=25,
            learning_method='batch',
            n_jobs=-1
        )
        
        self.stop_words = set(stopwords.words('english'))
        self.stop_words.update(['http', 'https', 'www', 'reddit', 'com', 'deleted'])
        
        logger.info(f"✅ TopicModeling initialisé ({n_topics} topics)")
    
    def preprocess_text(self, text):
        """Prétraitement texte pour topic modeling"""
        if not text or pd.isna(text):
            return ""
        
        text = str(text).lower()
        text = re.sub(r'http\S+|www\S+', '', text)
        text = re.sub(r'@\w+|#\w+', '', text)
        text = re.sub(r'[^a-zA-Z\s]', ' ', text)
        text = re.sub(r'\s+', ' ', text).strip()
        
        tokens = word_tokenize(text)
        tokens = [w for w in tokens if w not in self.stop_words and len(w) > 3]
        
        return ' '.join(tokens)
    
    def collect_documents(self):
        """Collecter documents pour LDA"""
        logger.info("📚 Collecte des documents")
        
        documents = []
        
        # Posts
        posts = self.db.posts.find({}, {'title': 1, 'text': 1})
        for post in posts:
            text = f"{post.get('title', '')} {post.get('text', '')}"
            if text.strip():
                documents.append(text)
        
        # Commentaires (échantillon si trop nombreux)
        comment_count = self.db.comments.count_documents({})
        if comment_count > 200:
            comments = self.db.comments.aggregate([
                {'$sample': {'size': 200}},
                {'$project': {'text': 1}}
            ])
        else:
            comments = self.db.comments.find({}, {'text': 1})
        
        for comment in comments:
            text = comment.get('text', '')
            if text.strip() and len(text) > 20:
                documents.append(text)
        
        logger.info(f"✅ {len(documents)} documents collectés")
        return documents
    
    def train_model(self):
        """Entraîner modèle LDA"""
        logger.info("🎓 Entraînement LDA")
        
        documents = self.collect_documents()
        
        if len(documents) < 20:
            logger.warning("⚠️  Pas assez de documents (< 20)")
            return False
        
        # Prétraiter
        processed = [self.preprocess_text(doc) for doc in documents]
        processed = [doc for doc in processed if len(doc) > 10]
        
        if len(processed) < 20:
            logger.warning("⚠️  Pas assez de documents valides après preprocessing")
            return False
        
        # Vectoriser
        doc_term_matrix = self.vectorizer.fit_transform(processed)
        logger.info(f"📊 Matrice: {doc_term_matrix.shape}")
        
        # Entraîner LDA
        self.lda_model.fit(doc_term_matrix)
        
        # Afficher topics
        topics = self.display_topics()
        
        # Sauvegarder
        self.save_model()
        
        return True
    
    def display_topics(self, n_words=8):
        """Afficher topics découverts"""
        logger.info("\n🏷️  Topics Découverts:")
        
        feature_names = self.vectorizer.get_feature_names_out()
        topics = []
        
        for topic_idx, topic in enumerate(self.lda_model.components_):
            top_words_idx = topic.argsort()[-n_words:][::-1]
            top_words = [feature_names[i] for i in top_words_idx]
            weights = [float(topic[i]) for i in top_words_idx]
            
            logger.info(f"\n   Topic {topic_idx + 1}: {', '.join(top_words)}")
            
            topics.append({
                'topic_id': topic_idx,
                'words': top_words,
                'weights': weights
            })
        
        # Sauvegarder dans MongoDB
        self.db.topics.delete_many({})
        if topics:
            self.db.topics.insert_many(topics)
        
        return topics
    
    def save_model(self):
        """Sauvegarder modèle"""
        with open('/app/data/lda_model.pkl', 'wb') as f:
            pickle.dump(self.lda_model, f)
        
        with open('/app/data/count_vectorizer.pkl', 'wb') as f:
            pickle.dump(self.vectorizer, f)
        
        logger.info("💾 Modèle LDA sauvegardé")
    
    def load_model(self):
        """Charger modèle"""
        try:
            with open('/app/data/lda_model.pkl', 'rb') as f:
                self.lda_model = pickle.load(f)
            
            with open('/app/data/count_vectorizer.pkl', 'rb') as f:
                self.vectorizer = pickle.load(f)
            
            logger.info("✅ Modèle LDA chargé")
            return True
        except FileNotFoundError:
            logger.warning("⚠️  Modèle LDA non trouvé")
            return False
    
    def predict_topic(self, text):
        """Prédire topic d'un texte"""
        if not self.lda_model:
            return -1
        
        processed = self.preprocess_text(text)
        if not processed or len(processed) < 10:
            return -1
        
        vec = self.vectorizer.transform([processed])
        topic_dist = self.lda_model.transform(vec)
        
        return int(topic_dist[0].argmax())
    
    def assign_topics_to_data(self):
        """Assigner topics aux données"""
        logger.info("🏷️  Attribution des topics")
        
        # Charger ou entraîner
        if not self.load_model():
            if not self.train_model():
                logger.error("❌ Impossible d'entraîner modèle")
                return
        
        # Posts
        posts = self.db.posts.find()
        posts_updated = 0
        
        for post in posts:
            text = f"{post.get('title', '')} {post.get('text', '')}"
            topic_id = self.predict_topic(text)
            
            self.db.posts.update_one(
                {'_id': post['_id']},
                {'$set': {'topic_id': topic_id}}
            )
            posts_updated += 1
        
        # Commentaires
        comments = self.db.comments.find()
        comments_updated = 0
        
        for comment in comments:
            text = comment.get('text', '')
            topic_id = self.predict_topic(text)
            
            self.db.comments.update_one(
                {'_id': comment['_id']},
                {'$set': {'topic_id': topic_id}}
            )
            comments_updated += 1
        
        logger.info(f"✅ Topics assignés: {posts_updated} posts, {comments_updated} commentaires")


if __name__ == "__main__":
    tm = TopicModeling(n_topics=5)
    tm.assign_topics_to_data()
