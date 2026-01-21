"""
Collecteur de données Reddit via API JSON publique
Envoie les données vers Kafka pour traitement Spark
"""

import requests
import json
import time
from datetime import datetime
from kafka import KafkaProducer
from kafka.errors import KafkaError
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class RedditCollector:
    def __init__(self, kafka_bootstrap_servers='kafka:29092'):
        self.session = requests.Session()
        self.session.headers.update({
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
        })
        
        # Producteur Kafka avec configuration robuste
        self.producer = KafkaProducer(
            bootstrap_servers=kafka_bootstrap_servers,
            value_serializer=lambda v: json.dumps(v).encode('utf-8'),
            acks='all',
            retries=3,
            max_in_flight_requests_per_connection=1
        )
        
        self.keywords = [
            'morocco sahara',
            'western sahara',
            'polisario',
            'morocco polisario',
            'sahara conflict',
            'morocco',
            'sahara',
            'north africa conflict',
            'maghreb',
            'algeria morocco'
        ]
        
        logger.info("✅ Collecteur initialisé")
    
    def search_reddit(self, query, limit=100):
        """Rechercher sur Reddit"""
        try:
            url = 'https://www.reddit.com/search.json'
            params = {
                'q': query,
                'limit': limit,
                'sort': 'new',
                't': 'all'
            }
            
            response = self.session.get(url, params=params, timeout=10)
            
            if response.status_code == 200:
                data = response.json()
                return data.get('data', {}).get('children', [])
            else:
                logger.warning(f"Status {response.status_code} pour: {query}")
                return []
                
        except Exception as e:
            logger.error(f"Erreur recherche {query}: {e}")
            return []
    
    def get_post_comments(self, subreddit, post_id, limit=100):
        """Récupérer les commentaires d'un post"""
        try:
            url = f'https://www.reddit.com/r/{subreddit}/comments/{post_id}.json'
            params = {'limit': limit}
            
            response = self.session.get(url, params=params, timeout=10)
            
            if response.status_code == 200:
                data = response.json()
                if len(data) > 1:
                    return data[1].get('data', {}).get('children', [])
            return []
            
        except Exception as e:
            logger.error(f"Erreur commentaires post {post_id}: {e}")
            return []
    
    def extract_post_data(self, post):
        """Extraire données pertinentes du post"""
        data = post.get('data', {})
        
        return {
            'type': 'post',
            'id': data.get('id'),
            'title': data.get('title', ''),
            'text': data.get('selftext', ''),
            'author': data.get('author', '[deleted]'),
            'subreddit': data.get('subreddit', ''),
            'score': data.get('score', 0),
            'upvote_ratio': data.get('upvote_ratio', 0.0),
            'num_comments': data.get('num_comments', 0),
            'created_utc': data.get('created_utc', 0),
            'url': data.get('url', ''),
            'permalink': f"https://reddit.com{data.get('permalink', '')}",
            'collected_at': datetime.utcnow().isoformat()
        }
    
    def extract_comment_data(self, comment, post_id):
        """Extraire données du commentaire"""
        data = comment.get('data', {})
        
        if data.get('kind') == 'more':
            return None
        
        return {
            'type': 'comment',
            'id': data.get('id'),
            'post_id': post_id,
            'text': data.get('body', ''),
            'author': data.get('author', '[deleted]'),
            'parent_id': data.get('parent_id', '').replace('t3_', '').replace('t1_', ''),
            'score': data.get('score', 0),
            'created_utc': data.get('created_utc', 0),
            'subreddit': data.get('subreddit', ''),
            'collected_at': datetime.utcnow().isoformat()
        }
    
    def send_to_kafka(self, topic, data):
        """Envoyer données à Kafka de manière robuste"""
        try:
            future = self.producer.send(topic, data)
            future.get(timeout=10)  # Attendre confirmation
            return True
        except KafkaError as e:
            logger.error(f"Erreur Kafka: {e}")
            return False
    
    def collect_and_send(self):
        """Collecter et envoyer à Kafka"""
        logger.info("🔍 Début de la collecte Reddit")
        
        posts_count = 0
        comments_count = 0
        
        for keyword in self.keywords:
            logger.info(f"Recherche: '{keyword}'")
            posts = self.search_reddit(keyword, limit=100)
            
            for post in posts:
                try:
                    # Extraire post
                    post_data = self.extract_post_data(post)
                    
                    # Envoyer à Kafka
                    if self.send_to_kafka('reddit-posts', post_data):
                        posts_count += 1
                    
                    # Récupérer commentaires
                    post_id = post_data['id']
                    subreddit = post_data['subreddit']
                    
                    if subreddit:
                        comments = self.get_post_comments(subreddit, post_id, limit=100)
                        
                        for comment in comments:
                            comment_data = self.extract_comment_data(comment, post_id)
                            if comment_data and comment_data['text']:
                                if self.send_to_kafka('reddit-comments', comment_data):
                                    comments_count += 1
                    
                    time.sleep(1)  # Rate limiting réduit
                    
                except Exception as e:
                    logger.error(f"Erreur traitement post: {e}")
                    continue
            
            time.sleep(2)
        
        self.producer.flush()
        logger.info(f"✅ Collecte terminée: {posts_count} posts, {comments_count} commentaires")
        
        return posts_count, comments_count
    
    def close(self):
        """Fermer proprement"""
        self.producer.close()
        logger.info("Collecteur fermé")


if __name__ == "__main__":
    collector = RedditCollector()
    try:
        collector.collect_and_send()
    finally:
        collector.close()