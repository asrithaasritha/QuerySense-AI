import chromadb
import numpy as np
import uuid

class ClusterSemanticCache:
    def __init__(self, encoder, gmm_model, threshold=0.91):
        self.encoder = encoder
        self.gmm = gmm_model
        self.threshold = threshold
        
        # Connect to the persistent database we just built
        # Note: Adjust path to "../chroma_db" if your folder saved one level up
        self.client = chromadb.PersistentClient(path="./chroma_db")
        
        # 1. The Main Database (Our 5000 news articles)
        self.news_db = self.client.get_collection(name="news_database")
        
        # 2. The Cache Database (Stores previous queries)
        # We specify 'cosine' space for accurate semantic similarity
        self.cache_db = self.client.get_or_create_collection(
            name="query_cache",
            metadata={"hnsw:space": "cosine"}
        )
        
        self.stats = {"queries_processed": 0, "cache_hits": 0}

    def search_and_cache(self, query: str):
        self.stats["queries_processed"] += 1
        
        # 1. Embed the user's query
        query_vector = self.encoder.encode([query])[0]
        
        # 2. Find Dominant Cluster (The Math part)
        cluster_probs = self.gmm.predict_proba([query_vector])[0]
        dominant_cluster = int(np.argmax(cluster_probs))
        
        # 3. Cluster-Filtered Cache Search (O(N/K) Speed)
        cache_results = self.cache_db.query(
            query_embeddings=[query_vector.tolist()],
            n_results=1,
            where={"cluster_id": dominant_cluster} # The Magic Filter
        )
        
        # ChromaDB returns 'distance' (0 is identical, 1 is completely different)
        # We convert it to similarity (1 - distance)
        if cache_results['distances'] and len(cache_results['distances'][0]) > 0:
            distance = cache_results['distances'][0][0]
            similarity = 1 - distance
            
            if similarity >= self.threshold:
                self.stats["cache_hits"] += 1
                cached_answer = cache_results['documents'][0][0]
                return {
                    "status": "hit", 
                    "result": cached_answer, 
                    "similarity": round(float(similarity), 4),
                    "cluster_id": dominant_cluster
                }

        # 4. CACHE MISS! Search the actual news database
        news_results = self.news_db.query(
            query_embeddings=[query_vector.tolist()],
            n_results=1
        )
        
        best_article = news_results['documents'][0][0] if news_results['documents'] else "No relevant article found."
        
        # 5. Save the new query and the answer to the cache
        query_id = str(uuid.uuid4())
        self.cache_db.add(
            ids=[query_id],
            embeddings=[query_vector.tolist()],
            documents=[best_article],
            metadatas=[{"cluster_id": dominant_cluster, "original_query": query}]
        )
        
        return {
            "status": "miss", 
            "result": best_article, 
            "similarity": None,
            "cluster_id": dominant_cluster
        }
        
    def clear(self):
        try:
            self.client.delete_collection("query_cache")
        except:
            pass
        self.cache_db = self.client.create_collection(name="query_cache", metadata={"hnsw:space": "cosine"})
        self.stats = {"queries_processed": 0, "cache_hits": 0}