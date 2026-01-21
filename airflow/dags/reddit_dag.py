"""
DAG Airflow - Pipeline Reddit Analysis
Orchestration complète du pipeline
"""

from airflow import DAG
from airflow.operators.python import PythonOperator
from datetime import datetime, timedelta
import sys
sys.path.append('/opt/airflow/app')

default_args = {
    'owner': 'reddit-analysis',
    'depends_on_past': False,
    'start_date': datetime(2025, 1, 1),
    'email_on_failure': False,
    'retries': 1,
    'retry_delay': timedelta(minutes=5),
}

dag = DAG(
    'reddit_analysis_pipeline',
    default_args=default_args,
    description='Pipeline complet analyse Reddit',
    schedule_interval=timedelta(hours=6),
    catchup=False,
    tags=['reddit', 'bigdata', 'nlp']
)


def collect_reddit(**kwargs):
    """Collecte Reddit"""
    from reddit_collector import RedditCollector
    
    collector = RedditCollector()
    try:
        posts, comments = collector.collect_and_send()
        print(f"✅ Collecté: {posts} posts, {comments} commentaires")
        return {'posts': posts, 'comments': comments}
    finally:
        collector.close()


def train_sentiment_model(**kwargs):
    """Entraîner modèle ML sentiment"""
    from sentiment_ml_trainer import SentimentMLTrainer
    
    trainer = SentimentMLTrainer()
    trainer.create_synthetic_training_data()
    trainer.train_model()
    trainer.analyze_reddit_data()
    print("✅ Sentiment analysis terminée")


def extract_topics(**kwargs):
    """Topic modeling"""
    from topic_modeling import TopicModeling
    
    tm = TopicModeling(n_topics=5)
    tm.assign_topics_to_data()
    print("✅ Topic modeling terminé")


def analyze_network(**kwargs):
    """Analyse réseau social"""
    from network_analyzer import NetworkAnalyzer
    
    analyzer = NetworkAnalyzer()
    analyzer.analyze()
    print("✅ Network analysis terminée")


# Définir tâches
task_collect = PythonOperator(
    task_id='collect_reddit_data',
    python_callable=collect_reddit,
    dag=dag,
)

task_sentiment = PythonOperator(
    task_id='sentiment_analysis',
    python_callable=train_sentiment_model,
    dag=dag,
)

task_topics = PythonOperator(
    task_id='topic_modeling',
    python_callable=extract_topics,
    dag=dag,
)

task_network = PythonOperator(
    task_id='network_analysis',
    python_callable=analyze_network,
    dag=dag,
)

# Dépendances
# Collecte d'abord, puis analyses en parallèle
task_collect >> [task_sentiment, task_topics, task_network]
