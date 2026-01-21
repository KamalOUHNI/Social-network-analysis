"""
Processeur Spark Streaming : Consomme Kafka et stocke dans MongoDB
Utilise PySpark Structured Streaming
"""

from pyspark.sql import SparkSession
from pyspark.sql.functions import *
from pyspark.sql.types import *
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class SparkStreamingProcessor:
    def __init__(self):
        logger.info("🚀 Initialisation Spark Streaming Processor")
        
        # Créer SparkSession avec packages nécessaires
        self.spark = SparkSession.builder \
            .appName("RedditStreamingAnalysis") \
            .master("spark://spark-master:7077") \
            .config("spark.jars.packages", 
                   "org.apache.spark:spark-sql-kafka-0-10_2.12:3.4.1,"
                   "org.mongodb.spark:mongo-spark-connector_2.12:10.1.1") \
            .config("spark.mongodb.write.connection.uri", "mongodb://mongodb:27017/") \
            .config("spark.mongodb.write.database", "reddit_db") \
            .config("spark.sql.streaming.checkpointLocation", "/tmp/spark-checkpoint") \
            .config("spark.executor.memory", "1g") \
            .config("spark.driver.memory", "1g") \
            .config("spark.sql.shuffle.partitions", "4") \
            .getOrCreate()
        
        self.spark.sparkContext.setLogLevel("WARN")
        logger.info("✅ Spark Session créée")
    
    def define_post_schema(self):
        """Schéma pour les posts Reddit"""
        return StructType([
            StructField("type", StringType(), True),
            StructField("id", StringType(), True),
            StructField("title", StringType(), True),
            StructField("text", StringType(), True),
            StructField("author", StringType(), True),
            StructField("subreddit", StringType(), True),
            StructField("score", IntegerType(), True),
            StructField("upvote_ratio", DoubleType(), True),
            StructField("num_comments", IntegerType(), True),
            StructField("created_utc", DoubleType(), True),
            StructField("url", StringType(), True),
            StructField("permalink", StringType(), True),
            StructField("collected_at", StringType(), True)
        ])
    
    def define_comment_schema(self):
        """Schéma pour les commentaires Reddit"""
        return StructType([
            StructField("type", StringType(), True),
            StructField("id", StringType(), True),
            StructField("post_id", StringType(), True),
            StructField("text", StringType(), True),
            StructField("author", StringType(), True),
            StructField("parent_id", StringType(), True),
            StructField("score", IntegerType(), True),
            StructField("created_utc", DoubleType(), True),
            StructField("subreddit", StringType(), True),
            StructField("collected_at", StringType(), True)
        ])
    
    def process_posts_stream(self):
        """Traiter le stream des posts"""
        logger.info("📊 Configuration du stream des posts")
        
        # Lire depuis Kafka
        kafka_df = self.spark \
            .readStream \
            .format("kafka") \
            .option("kafka.bootstrap.servers", "kafka:29092") \
            .option("subscribe", "reddit-posts") \
            .option("startingOffsets", "earliest") \
            .option("failOnDataLoss", "false") \
            .load()
        
        # Parser JSON
        post_schema = self.define_post_schema()
        posts_df = kafka_df.select(
            from_json(col("value").cast("string"), post_schema).alias("data"),
            col("timestamp").alias("kafka_timestamp")
        ).select("data.*", "kafka_timestamp")
        
        # Enrichir les données
        enriched_posts = posts_df \
            .withColumn("text_length", length(col("text"))) \
            .withColumn("title_length", length(col("title"))) \
            .withColumn("engagement_score", 
                       col("score") + (col("num_comments") * 2)) \
            .withColumn("processed_at", current_timestamp()) \
            .filter(col("id").isNotNull())  # Filtrer nulls
        
        # Écrire dans MongoDB
        query = enriched_posts \
            .writeStream \
            .outputMode("append") \
            .format("mongodb") \
            .option("spark.mongodb.write.connection.uri", 
                   "mongodb://mongodb:27017/reddit_db.posts") \
            .option("checkpointLocation", "/tmp/checkpoint-posts") \
            .option("forceDeleteTempCheckpointLocation", "true") \
            .trigger(processingTime='10 seconds') \
            .start()
        
        logger.info("✅ Stream posts démarré")
        return query
    
    def process_comments_stream(self):
        """Traiter le stream des commentaires"""
        logger.info("💬 Configuration du stream des commentaires")
        
        # Lire depuis Kafka
        kafka_df = self.spark \
            .readStream \
            .format("kafka") \
            .option("kafka.bootstrap.servers", "kafka:29092") \
            .option("subscribe", "reddit-comments") \
            .option("startingOffsets", "earliest") \
            .option("failOnDataLoss", "false") \
            .load()
        
        # Parser JSON
        comment_schema = self.define_comment_schema()
        comments_df = kafka_df.select(
            from_json(col("value").cast("string"), comment_schema).alias("data"),
            col("timestamp").alias("kafka_timestamp")
        ).select("data.*", "kafka_timestamp")
        
        # Enrichir
        enriched_comments = comments_df \
            .withColumn("text_length", length(col("text"))) \
            .withColumn("processed_at", current_timestamp()) \
            .filter(col("id").isNotNull()) \
            .filter(col("text").isNotNull())
        
        # Écrire dans MongoDB
        query = enriched_comments \
            .writeStream \
            .outputMode("append") \
            .format("mongodb") \
            .option("spark.mongodb.write.connection.uri", 
                   "mongodb://mongodb:27017/reddit_db.comments") \
            .option("checkpointLocation", "/tmp/checkpoint-comments") \
            .option("forceDeleteTempCheckpointLocation", "true") \
            .trigger(processingTime='10 seconds') \
            .start()
        
        logger.info("✅ Stream commentaires démarré")
        return query
    
    def run(self):
        """Démarrer le traitement Spark Streaming"""
        logger.info("🎯 Démarrage Spark Streaming Processor")
        
        try:
            # Démarrer les deux streams
            posts_query = self.process_posts_stream()
            comments_query = self.process_comments_stream()
            
            logger.info("✅ Les deux streams sont actifs")
            logger.info("📡 En attente de données depuis Kafka...")
            logger.info("🌐 Spark UI disponible sur http://localhost:4040")
            
            # Attendre les streams (bloquant)
            self.spark.streams.awaitAnyTermination()
            
        except KeyboardInterrupt:
            logger.info("⏸️  Arrêt demandé par l'utilisateur")
            self.stop()
        except Exception as e:
            logger.error(f"❌ Erreur Spark Streaming: {e}")
            raise
    
    def stop(self):
        """Arrêter proprement"""
        logger.info("🛑 Arrêt des streams Spark")
        for query in self.spark.streams.active:
            query.stop()
        self.spark.stop()
        logger.info("✅ Spark arrêté proprement")


if __name__ == "__main__":
    processor = SparkStreamingProcessor()
    processor.run()
