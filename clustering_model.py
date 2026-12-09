import numpy as np
import pandas as pd
from collections import Counter
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.cluster import KMeans, DBSCAN
from sklearn_extra.cluster import KMedoids
from fcmeans import FCM
from sklearn.metrics import silhouette_score, davies_bouldin_score
from gensim import corpora
from gensim.models.coherencemodel import CoherenceModel
from wordcloud import WordCloud
import matplotlib.pyplot as plt
from umap.umap_ import UMAP
#------------------------------------------------------------------------------------
#                User-defined function: TOPIC EXTRACTION & EVALUATION 
#------------------------------------------------------------------------------------
class ClusteringTopicModel:
    def __init__(self, data, tokens, method="kmeans",year=None, save_name=None):
        self.data = data
        self.tokens = tokens
        self.method = method.lower()
        self.labels = None
        self.topics = None
        self.year = year
        self.save_name = save_name

    def preprocess(self, scale="zscore", noise_level=0.0):
        if scale == "zscore":
            scaler = StandardScaler()
        elif scale == "minmax":
            scaler = MinMaxScaler()
        else:
            raise ValueError("Unknown scaling method. Choose 'zscore' or 'minmax'.")
        
        self.data = scaler.fit_transform(self.data)
        if noise_level > 0.0:
            noise = np.random.normal(0, noise_level, self.data.shape)
            self.data += noise

    def cluster(self, **kwargs):
        if self.method == "dbscan":
            umap_embedding = UMAP(n_components=3).fit_transform(self.data)  # Better than t-SNE
            cluster_model = DBSCAN(eps=kwargs.get("eps", 0.5), min_samples=kwargs.get("min_samples", 5))
            self.labels = cluster_model.fit_predict(umap_embedding)
        elif self.method == "kmeans":
            cluster_model = KMeans(n_clusters=kwargs.get("n_clusters", 3), random_state=42)
            self.labels = cluster_model.fit_predict(self.data)
        elif self.method == "spherical_kmeans":
            from sklearn.preprocessing import normalize
            data_normalized = normalize(self.data)  # Normalize data to unit vectors
            cluster_model = KMeans(n_clusters=kwargs.get("n_clusters", 3), init="k-means++")
            self.labels = cluster_model.fit_predict(data_normalized)
        elif self.method == "fcm":
            fcm = FCM(n_clusters=kwargs.get("n_clusters", 3))
            fcm.fit(self.data)
            self.labels = np.argmax(fcm.u, axis=1)
            print("Fuzzy C-Means clustering completed.")
            return
        else:
            raise ValueError(f"Unknown clustering method: {self.method}")

        print(f"Cluster distribution: {Counter(self.labels)}")
        
    def extract_topics(self, top_n=10):
        if self.labels is None:
            raise ValueError("Run clustering before extracting topics.")

        topics = []

        for cluster_label in sorted(set(self.labels) - {-1}):
            try:
                cluster_tokens = [
                    self.tokens[i] for i in range(min(len(self.labels), len(self.tokens)))
                    if self.labels[i] == cluster_label
                ]
                flat_tokens = [word for doc in cluster_tokens for word in doc] if cluster_tokens else []

                if not flat_tokens:
                    raise ValueError(f"Cluster {cluster_label} has no tokens.")

                topics.append(Counter(flat_tokens).most_common(top_n))

            except (IndexError, ValueError) as e:
                print(f"Error in cluster {cluster_label}: {e}. Reducing topic count.")
                topics.append([("No words", 0)] if not flat_tokens else Counter(flat_tokens).most_common(max(1, top_n // 2)))

        self.topics = [[word for word, _ in cluster] for cluster in topics]
        return self.topics

    def get_coherence(self, measure="c_v"):
        valid_tokens = [doc for doc in self.tokens if len(doc) > 0]
        dictionary = corpora.Dictionary(valid_tokens)
        corpus = [dictionary.doc2bow(text) for text in valid_tokens]
        topics_extracted = [[word for word in topic] for topic in self.topics]
        cm = CoherenceModel(topics=topics_extracted, texts=valid_tokens, corpus=corpus, dictionary=dictionary, coherence=measure)
        return cm.get_coherence()

    def evaluate(self):
        results = []
        for measure in ['c_v', 'u_mass', 'c_npmi', 'c_uci']:
            try:
                coherence = self.get_coherence(measure)
                results.append({"Metric": measure, "Score": coherence})
            except:
                results.append({"Metric": measure, "Score": None})
        
        if len(set(self.labels)) > 1:
            results.append({"Metric": "Silhouette", "Score": silhouette_score(self.data, self.labels)})
            results.append({"Metric": "Davies-Bouldin", "Score": davies_bouldin_score(self.data, self.labels)})
        
        return pd.DataFrame(results)
    
    def visualize_topics(self):
        """Generate word clouds for topics."""
        if self.topics is None:
            raise ValueError("No topics to visualize. Run extract_topics first.")

        for i, topic in enumerate(self.topics):
            if "No words" in topic:
                print(f"Topic {i + 1}: Empty cluster")
                continue

            wordcloud = WordCloud(background_color='white').generate_from_frequencies(dict(Counter(topic)))
            plt.figure(figsize=(10, 5))
            plt.imshow(wordcloud, interpolation="bilinear")
            plt.axis('off')
            plt.title(f"Word Cloud of Article Titles of Topic {i + 1}", fontsize=16, fontname="Times New Roman") 
            plt.tight_layout() 
            plt.savefig(f"Wordcloud_article_titles of Topic {i + 1} of {self.save_name}.png", dpi=750)

       
    
   