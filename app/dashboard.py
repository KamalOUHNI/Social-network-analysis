"""
Dashboard Streamlit - Analyse Reddit Maroc-Polisario
Compatible avec kafka_to_mongo.py
"""

import streamlit as st
import pandas as pd
from pymongo import MongoClient
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime
import os

st.set_page_config(
    page_title="Reddit Analysis - Maroc/Polisario",
    page_icon="🔍",
    layout="wide"
)


@st.cache_resource
def get_mongodb():
    """Connexion MongoDB"""
    try:
        client = MongoClient('mongodb://mongodb:27017/', serverSelectionTimeoutMS=5000)
        # Test connexion
        client.server_info()
        return client['reddit_db']
    except Exception as e:
        st.error(f"❌ Erreur connexion MongoDB: {e}")
        return None


def load_posts(db):
    """Charger posts avec gestion d'erreur"""
    if db is None:
        return []
    try:
        return list(db.posts.find())
    except Exception as e:
        st.error(f"Erreur chargement posts: {e}")
        return []


def load_comments(db):
    """Charger commentaires avec gestion d'erreur"""
    if db is None:
        return []
    try:
        return list(db.comments.find())
    except Exception as e:
        st.error(f"Erreur chargement commentaires: {e}")
        return []


def load_network_users(db):
    """Charger utilisateurs réseau"""
    if db is None:
        return []
    try:
        users = list(db.network_users.find())
        return users if users else []
    except:
        return []


def load_topics(db):
    """Charger topics"""
    if db is None:
        return []
    try:
        topics = list(db.topics.find())
        return topics if topics else []
    except:
        return []


def main():
    st.title("🔍 Analyse Reddit : Conflit Maroc-Polisario")
    st.markdown("---")
    
    db = get_mongodb()
    
    if db is None:
        st.error("Impossible de se connecter à MongoDB. Vérifiez que le conteneur mongodb est actif.")
        return
    
    # Sidebar
    page = st.sidebar.selectbox(
        "📊 Navigation",
        [
            "Vue d'Ensemble",
            "Analyse de Sentiments",
            "Réseau Social",
            "Topics Dominants",
            "Évolution Temporelle"
        ]
    )
    
    if page == "Vue d'Ensemble":
        show_overview(db)
    elif page == "Analyse de Sentiments":
        show_sentiment(db)
    elif page == "Réseau Social":
        show_network(db)
    elif page == "Topics Dominants":
        show_topics(db)
    elif page == "Évolution Temporelle":
        show_temporal(db)


def show_overview(db):
    """Vue d'ensemble - KPIs et distribution"""
    st.header("📊 Vue d'Ensemble")
    
    posts = load_posts(db)
    comments = load_comments(db)
    users = load_network_users(db)
    
    if not posts:
        st.warning("⚠️ Aucune donnée disponible. Exécutez d'abord kafka_to_mongo.py")
        return
    
    # KPIs
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("📝 Posts", len(posts))
    
    with col2:
        st.metric("💬 Commentaires", len(comments))
    
    with col3:
        unique_users = len(set([p.get('author') for p in posts if p.get('author')] + 
                               [c.get('author') for c in comments if c.get('author')]))
        st.metric("👥 Utilisateurs", unique_users)
    
    with col4:
        if posts:
            avg_score = sum(p.get('score', 0) for p in posts) / len(posts)
            st.metric("⭐ Score Moyen", f"{avg_score:.1f}")
    
    st.markdown("---")
    
    # Distribution par subreddit
    if posts:
        st.subheader("📍 Distribution par Subreddit")
        
        subreddit_counts = {}
        for post in posts:
            sr = post.get('subreddit', 'Unknown')
            if sr:
                subreddit_counts[sr] = subreddit_counts.get(sr, 0) + 1
        
        if subreddit_counts:
            df_sub = pd.DataFrame(list(subreddit_counts.items()), 
                                 columns=['Subreddit', 'Nombre de Posts'])
            df_sub = df_sub.sort_values('Nombre de Posts', ascending=False).head(10)
            
            fig = px.bar(df_sub, x='Subreddit', y='Nombre de Posts',
                        color='Nombre de Posts',
                        color_continuous_scale='Blues',
                        title="Top 10 Subreddits")
            fig.update_layout(showlegend=False)
            st.plotly_chart(fig, use_container_width=True)
    
    # Top posts
    if posts:
        st.subheader("🔥 Posts les Plus Engageants")
        
        sorted_posts = sorted(
            posts, 
            key=lambda x: x.get('engagement_score', x.get('score', 0)),
            reverse=True
        )[:5]
        
        for i, post in enumerate(sorted_posts, 1):
            with st.expander(f"#{i} - {post.get('title', 'Sans titre')[:80]}..."):
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.write(f"**Score:** {post.get('score', 0)}")
                with col2:
                    st.write(f"**Commentaires:** {post.get('num_comments', 0)}")
                with col3:
                    st.write(f"**Auteur:** {post.get('author', 'N/A')}")


def show_sentiment(db):
    """Analyse de sentiments"""
    st.header("💬 Analyse de Sentiments")
    
    posts = load_posts(db)
    comments = load_comments(db)
    
    if not posts:
        st.warning("⚠️ Aucune donnée. Exécutez sentiment_ml_trainer.py")
        return
    
    # Vérifier si sentiments analysés
    has_sentiment = any(p.get('sentiment_ml') for p in posts)
    
    if not has_sentiment:
        st.warning("⚠️ Sentiments non analysés. Exécutez: `docker exec -it reddit-app python /app/sentiment_ml_trainer.py`")
        return
    
    # Distribution sentiments posts
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Sentiments des Posts")
        
        sentiment_counts = {}
        for post in posts:
            sent = post.get('sentiment_ml', 'unknown')
            if sent != 'unknown':
                sentiment_counts[sent] = sentiment_counts.get(sent, 0) + 1
        
        if sentiment_counts:
            df_sent = pd.DataFrame(list(sentiment_counts.items()),
                                  columns=['Sentiment', 'Nombre'])
            
            colors = {'positive': '#2ecc71', 'neutral': '#95a5a6', 'negative': '#e74c3c'}
            
            fig = px.pie(df_sent, values='Nombre', names='Sentiment',
                        title="Distribution des Sentiments",
                        color='Sentiment',
                        color_discrete_map=colors)
            fig.update_traces(textposition='inside', textinfo='percent+label')
            st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.subheader("Sentiments des Commentaires")
        
        comment_sent_counts = {}
        for comment in comments:
            sent = comment.get('sentiment_ml', 'unknown')
            if sent != 'unknown':
                comment_sent_counts[sent] = comment_sent_counts.get(sent, 0) + 1
        
        if comment_sent_counts:
            df_csent = pd.DataFrame(list(comment_sent_counts.items()),
                                   columns=['Sentiment', 'Nombre'])
            
            fig = px.pie(df_csent, values='Nombre', names='Sentiment',
                        title="Distribution des Sentiments",
                        color='Sentiment',
                        color_discrete_map=colors)
            fig.update_traces(textposition='inside', textinfo='percent+label')
            st.plotly_chart(fig, use_container_width=True)
    
    # Statistiques
    st.markdown("---")
    st.subheader("📊 Statistiques Détaillées")
    
    if posts:
        total_posts = len([p for p in posts if p.get('sentiment_ml')])
        if total_posts > 0:
            pos_posts = sum(1 for p in posts if p.get('sentiment_ml') == 'positive')
            neu_posts = sum(1 for p in posts if p.get('sentiment_ml') == 'neutral')
            neg_posts = sum(1 for p in posts if p.get('sentiment_ml') == 'negative')
            
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("✅ Positifs", f"{pos_posts} ({100*pos_posts/total_posts:.1f}%)")
            with col2:
                st.metric("⚪ Neutres", f"{neu_posts} ({100*neu_posts/total_posts:.1f}%)")
            with col3:
                st.metric("❌ Négatifs", f"{neg_posts} ({100*neg_posts/total_posts:.1f}%)")


def show_network(db):
    """Analyse réseau social"""
    st.header("🌐 Analyse du Réseau Social")
    
    users = load_network_users(db)
    
    if not users:
        st.warning("⚠️ Aucune donnée réseau. Exécutez: `docker exec -it reddit-app python /app/network_analyzer.py`")
        return
    
    # KPIs réseau
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric("👥 Utilisateurs", len(users))
    
    with col2:
        communities = len(set(u.get('community_id', -1) for u in users if u.get('community_id', -1) >= 0))
        st.metric("🏘️ Communautés", communities)
    
    with col3:
        total_interactions = sum(u.get('in_degree', 0) + u.get('out_degree', 0) for u in users)
        st.metric("🔗 Interactions", total_interactions)
    
    st.markdown("---")
    
    # Top influenceurs
    st.subheader("🌟 Top 10 Influenceurs (PageRank)")
    
    df_users = pd.DataFrame(users)
    if 'pagerank' in df_users.columns:
        top_users = df_users.nlargest(10, 'pagerank')
        
        fig = px.bar(top_users, x='username', y='pagerank',
                    title="Top 10 Utilisateurs par PageRank",
                    color='pagerank',
                    color_continuous_scale='Viridis')
        fig.update_layout(showlegend=False, xaxis_title="", yaxis_title="PageRank")
        st.plotly_chart(fig, use_container_width=True)
    
    # Distribution communautés
    st.markdown("---")
    st.subheader("🏘️ Distribution des Communautés")
    
    community_sizes = {}
    for user in users:
        comm_id = user.get('community_id', -1)
        if comm_id >= 0:
            community_sizes[comm_id] = community_sizes.get(comm_id, 0) + 1
    
    if community_sizes:
        df_comm = pd.DataFrame(list(community_sizes.items()),
                              columns=['Communauté', 'Membres'])
        df_comm = df_comm.sort_values('Membres', ascending=False).head(10)
        
        fig = px.bar(df_comm, x='Communauté', y='Membres',
                    title="Top 10 Communautés par Taille",
                    color='Membres',
                    color_continuous_scale='Reds')
        fig.update_layout(showlegend=False)
        st.plotly_chart(fig, use_container_width=True)
    
    # Visualisation réseau
    st.markdown("---")
    st.subheader("🕸️ Visualisation du Réseau")
    
    if os.path.exists('/app/data/network_viz.png'):
        st.image('/app/data/network_viz.png', 
                use_column_width=True, 
                caption="Graphe du réseau social (nœuds colorés par communauté)")
    else:
        st.info("Visualisation non disponible. Lancez l'analyse réseau.")


def show_topics(db):
    """Topics dominants"""
    st.header("📝 Topics Dominants")
    
    topics = load_topics(db)
    posts = load_posts(db)
    
    if not topics:
        st.warning("⚠️ Aucun topic. Exécutez: `docker exec -it reddit-app python /app/topic_modeling.py`")
        return
    
    # Afficher topics
    st.subheader("🏷️ Topics Découverts")
    
    for topic in sorted(topics, key=lambda x: x.get('topic_id', 0)):
        with st.expander(f"📌 Topic {topic.get('topic_id', 0) + 1}"):
            words = topic.get('words', [])
            st.write(f"**Mots-clés:** {', '.join(words[:10])}")
    
    st.markdown("---")
    
    # Distribution posts par topic
    st.subheader("📊 Distribution des Posts par Topic")
    
    topic_counts = {}
    for post in posts:
        topic_id = post.get('topic_id', -1)
        if topic_id >= 0:
            topic_counts[f"Topic {topic_id + 1}"] = topic_counts.get(f"Topic {topic_id + 1}", 0) + 1
    
    if topic_counts:
        df_topics = pd.DataFrame(list(topic_counts.items()),
                                columns=['Topic', 'Nombre de Posts'])
        df_topics = df_topics.sort_values('Nombre de Posts', ascending=False)
        
        fig = px.bar(df_topics, x='Topic', y='Nombre de Posts',
                    title="Répartition des Posts par Topic",
                    color='Nombre de Posts',
                    color_continuous_scale='Greens')
        fig.update_layout(showlegend=False)
        st.plotly_chart(fig, use_container_width=True)
    
    # Sentiment par topic
    st.markdown("---")
    st.subheader("💭 Sentiment par Topic")
    
    topic_sentiment = {}
    for post in posts:
        topic_id = post.get('topic_id', -1)
        sentiment = post.get('sentiment_ml', 'unknown')
        
        if topic_id >= 0 and sentiment != 'unknown':
            topic_name = f"Topic {topic_id + 1}"
            if topic_name not in topic_sentiment:
                topic_sentiment[topic_name] = {}
            topic_sentiment[topic_name][sentiment] = topic_sentiment[topic_name].get(sentiment, 0) + 1
    
    if topic_sentiment:
        data = []
        for topic, sentiments in topic_sentiment.items():
            for sentiment, count in sentiments.items():
                data.append({'Topic': topic, 'Sentiment': sentiment, 'Count': count})
        
        df_ts = pd.DataFrame(data)
        
        fig = px.bar(df_ts, x='Topic', y='Count', color='Sentiment',
                    title="Distribution des Sentiments par Topic",
                    barmode='group',
                    color_discrete_map={'positive': '#2ecc71', 
                                       'neutral': '#95a5a6', 
                                       'negative': '#e74c3c'})
        st.plotly_chart(fig, use_container_width=True)


def show_temporal(db):
    """Évolution temporelle"""
    st.header("📈 Évolution Temporelle")
    
    posts = load_posts(db)
    
    if not posts:
        st.warning("⚠️ Aucune donnée disponible.")
        return
    
    # Préparer données
    df_posts = pd.DataFrame(posts)
    
    if 'created_utc' not in df_posts.columns:
        st.error("Données temporelles manquantes")
        return
    
    df_posts['date'] = pd.to_datetime(df_posts['created_utc'], unit='s').dt.date
    
    # Posts par jour
    st.subheader("📅 Nombre de Posts par Jour")
    
    posts_per_day = df_posts.groupby('date').size().reset_index(name='Nombre de Posts')
    posts_per_day = posts_per_day.sort_values('date')
    
    fig = px.line(posts_per_day, x='date', y='Nombre de Posts',
                 title="Évolution du Nombre de Posts",
                 markers=True)
    fig.update_traces(line_color='#3498db', line_width=3)
    fig.update_layout(xaxis_title="Date", yaxis_title="Posts")
    st.plotly_chart(fig, use_container_width=True)
    
    # Sentiment au fil du temps
    if 'sentiment_ml' in df_posts.columns:
        st.markdown("---")
        st.subheader("💭 Évolution du Sentiment")
        
        df_sent = df_posts[df_posts['sentiment_ml'].notna()]
        df_sent = df_sent.groupby(['date', 'sentiment_ml']).size().reset_index(name='Count')
        
        if not df_sent.empty:
            fig = px.line(df_sent, x='date', y='Count', color='sentiment_ml',
                         title="Évolution des Sentiments dans le Temps",
                         markers=True,
                         color_discrete_map={'positive': '#2ecc71', 
                                            'neutral': '#95a5a6', 
                                            'negative': '#e74c3c'})
            fig.update_layout(xaxis_title="Date", yaxis_title="Nombre de Posts")
            st.plotly_chart(fig, use_container_width=True)


if __name__ == "__main__":
    main()