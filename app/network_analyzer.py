"""
Analyse de réseau social : communautés, influenceurs, centralités
"""

import networkx as nx
from pymongo import MongoClient
import community as community_louvain
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pickle
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class NetworkAnalyzer:
    def __init__(self, mongodb_uri='mongodb://mongodb:27017/'):
        self.client = MongoClient(mongodb_uri)
        self.db = self.client['reddit_db']
        self.graph = nx.DiGraph()
        
        logger.info("✅ NetworkAnalyzer initialisé")
    
    def build_network(self):
        """Construire graphe d'interactions"""
        logger.info("🕸️  Construction du réseau")
        
        posts = list(self.db.posts.find({}, {'id': 1, 'author': 1}))
        comments = list(self.db.comments.find({}, {'id': 1, 'author': 1, 'post_id': 1}))
        
        # Mapping post_id -> author
        post_authors = {
            p['id']: p['author'] 
            for p in posts 
            if p.get('author') and p['author'] != '[deleted]'
        }
        
        # Nœuds (utilisateurs)
        authors = set()
        for p in posts:
            if p.get('author') and p['author'] != '[deleted]':
                authors.add(p['author'])
        
        for c in comments:
            if c.get('author') and c['author'] != '[deleted]':
                authors.add(c['author'])
        
        self.graph.add_nodes_from(authors)
        
        # Arêtes (commentaire = interaction)
        for comment in comments:
            commenter = comment.get('author')
            post_id = comment.get('post_id')
            
            if not commenter or commenter == '[deleted]':
                continue
            
            if post_id in post_authors:
                post_author = post_authors[post_id]
                
                if post_author and post_author != '[deleted]' and commenter != post_author:
                    if self.graph.has_edge(commenter, post_author):
                        self.graph[commenter][post_author]['weight'] += 1
                    else:
                        self.graph.add_edge(commenter, post_author, weight=1)
        
        logger.info(f"✅ Réseau: {self.graph.number_of_nodes()} nœuds, {self.graph.number_of_edges()} arêtes")
        return self.graph
    
    def calculate_centralities(self):
        """Calculer centralités"""
        logger.info("📊 Calcul des centralités")
        
        if self.graph.number_of_nodes() == 0:
            logger.warning("⚠️  Graphe vide")
            return {}
        
        centralities = {}
        
        try:
            centralities['degree'] = nx.degree_centrality(self.graph)
            
            # Betweenness (échantillonnage si grand graphe)
            if self.graph.number_of_nodes() < 300:
                centralities['betweenness'] = nx.betweenness_centrality(self.graph)
            else:
                centralities['betweenness'] = nx.betweenness_centrality(
                    self.graph, k=min(100, self.graph.number_of_nodes())
                )
            
            # PageRank
            centralities['pagerank'] = nx.pagerank(self.graph, max_iter=100)
            
        except Exception as e:
            logger.error(f"❌ Erreur centralités: {e}")
        
        return centralities
    
    def detect_communities(self):
        """Détecter communautés (Louvain)"""
        logger.info("👥 Détection de communautés")
        
        if self.graph.number_of_nodes() == 0:
            return {}
        
        undirected = self.graph.to_undirected()
        
        try:
            communities = community_louvain.best_partition(undirected)
            modularity = community_louvain.modularity(communities, undirected)
            
            community_sizes = {}
            for node, comm_id in communities.items():
                community_sizes[comm_id] = community_sizes.get(comm_id, 0) + 1
            
            logger.info(f"✅ Modularité: {modularity:.3f}")
            logger.info(f"✅ {len(community_sizes)} communautés détectées")
            
            return communities
            
        except Exception as e:
            logger.error(f"❌ Erreur communautés: {e}")
            return {}
    
    def identify_influencers(self, top_n=10):
        """Identifier top influenceurs"""
        logger.info(f"🌟 Identification des top {top_n} influenceurs")
        
        centralities = self.calculate_centralities()
        influencers = {}
        
        for metric_name, metric_values in centralities.items():
            if not metric_values:
                continue
            
            sorted_users = sorted(
                metric_values.items(),
                key=lambda x: x[1],
                reverse=True
            )[:top_n]
            
            influencers[metric_name] = sorted_users
            
            logger.info(f"\n🔝 Top 5 - {metric_name}:")
            for user, score in sorted_users[:5]:
                logger.info(f"   {user}: {score:.4f}")
        
        return influencers
    
    def save_network_data(self):
        """Sauvegarder données réseau dans MongoDB"""
        logger.info("💾 Sauvegarde des données réseau")
        
        centralities = self.calculate_centralities()
        communities = self.detect_communities()
        
        user_data = []
        
        for node in self.graph.nodes():
            data = {
                'username': node,
                'degree_centrality': centralities.get('degree', {}).get(node, 0),
                'betweenness_centrality': centralities.get('betweenness', {}).get(node, 0),
                'pagerank': centralities.get('pagerank', {}).get(node, 0),
                'community_id': communities.get(node, -1),
                'in_degree': self.graph.in_degree(node),
                'out_degree': self.graph.out_degree(node)
            }
            user_data.append(data)
        
        self.db.network_users.delete_many({})
        if user_data:
            self.db.network_users.insert_many(user_data)
        
        # Sauvegarder graphe
        with open('/app/data/network_graph.pkl', 'wb') as f:
            pickle.dump(self.graph, f)
        
        logger.info(f"✅ {len(user_data)} utilisateurs sauvegardés")
    
    def visualize_network(self, output_path='/app/data/network_viz.png'):
        """Créer visualisation réseau"""
        logger.info("🎨 Création visualisation")
        
        if self.graph.number_of_nodes() == 0:
            logger.warning("⚠️  Graphe vide, pas de visualisation")
            return
        
        try:
            plt.figure(figsize=(14, 10))
            
            # Limiter à top nœuds si grand graphe
            if self.graph.number_of_nodes() > 80:
                degrees = dict(self.graph.degree())
                top_nodes = sorted(degrees, key=degrees.get, reverse=True)[:80]
                subgraph = self.graph.subgraph(top_nodes)
            else:
                subgraph = self.graph
            
            pos = nx.spring_layout(subgraph, k=0.5, iterations=50, seed=42)
            
            # Communautés
            communities = self.detect_communities()
            node_colors = [communities.get(node, 0) for node in subgraph.nodes()]
            
            # Tailles
            node_sizes = [subgraph.degree(node) * 60 + 120 for node in subgraph.nodes()]
            
            # Dessiner
            nx.draw_networkx_nodes(
                subgraph, pos,
                node_color=node_colors,
                node_size=node_sizes,
                alpha=0.8,
                cmap=plt.cm.tab20
            )
            
            nx.draw_networkx_edges(
                subgraph, pos,
                alpha=0.25,
                arrows=True,
                arrowsize=12,
                width=0.8
            )
            
            plt.title("Réseau Social Reddit - Conflit Maroc-Polisario", 
                     fontsize=18, fontweight='bold')
            plt.axis('off')
            plt.tight_layout()
            plt.savefig(output_path, dpi=200, bbox_inches='tight', facecolor='white')
            plt.close()
            
            logger.info(f"✅ Visualisation sauvegardée: {output_path}")
            
        except Exception as e:
            logger.error(f"❌ Erreur visualisation: {e}")
    
    def analyze(self):
        """Analyse complète"""
        logger.info("🚀 Démarrage analyse réseau")
        
        self.build_network()
        self.identify_influencers(top_n=10)
        self.save_network_data()
        self.visualize_network()
        
        logger.info("✅ Analyse réseau terminée")


if __name__ == "__main__":
    analyzer = NetworkAnalyzer()
    analyzer.analyze()
