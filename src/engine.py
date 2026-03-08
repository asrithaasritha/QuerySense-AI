import os
import joblib
import numpy as np
import chromadb
from sklearn.datasets import fetch_20newsgroups
from sentence_transformers import SentenceTransformer
from sklearn.mixture import GaussianMixture

# Configuration
MODEL_DIR = "../models"
DB_DIR = "../chroma_db"
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(DB_DIR, exist_ok=True)

def train_and_build_db():
    print("1. Fetching and cleaning data...")
    dataset = fetch_20newsgroups(subset='train', remove=('headers', 'footers', 'quotes'))
    
    # Keeping it to 5,000 articles for faster local testing. 
    # You can remove the [:5000] later to process all 20,000.
    texts = [text for text in dataset.data if len(text.strip()) > 50][:5000]
    # Create unique IDs for ChromaDB
    doc_ids = [f"doc_{i}" for i in range(len(texts))]

    print("2. Generating Embeddings (This will take a moment)...")
    encoder = SentenceTransformer('all-MiniLM-L6-v2')
    embeddings = encoder.encode(texts, show_progress_bar=True)
    
    print("3. Training Gaussian Mixture Model (GMM)...")
    # For speed right now, we will lock it to 15 clusters. 
    # You can re-add the BIC loop later if you want to test multiple sizes.
    optimal_clusters = 15
    gmm = GaussianMixture(n_components=optimal_clusters, covariance_type='full', random_state=42)
    gmm.fit(embeddings)
    
    print("4. Saving GMM Model...")
    joblib.dump(gmm, os.path.join(MODEL_DIR, "gmm_model.pkl"))

    print("5. Initializing ChromaDB and Storing Documents...")
    # This creates a folder on your hard drive to save the database permanently
    client = chromadb.PersistentClient(path=DB_DIR)
    
    # We clear the old collection if it exists so we start fresh
    try:
        client.delete_collection(name="news_database")
    except:
        pass
        
    collection = client.create_collection(name="news_database")
    
    # We need to assign each document its dominant cluster so we can filter by it later
    cluster_probs = gmm.predict_proba(embeddings)
    dominant_clusters = np.argmax(cluster_probs, axis=1)
    
    # Create metadata tags for every document
    metadatas = [{"cluster_id": int(cluster)} for cluster in dominant_clusters]
    
    # Add everything to ChromaDB in batches to prevent memory crashes
    batch_size = 1000
    for i in range(0, len(texts), batch_size):
        end = min(i + batch_size, len(texts))
        collection.add(
            ids=doc_ids[i:end],
            embeddings=embeddings[i:end].tolist(),
            documents=texts[i:end],
            metadatas=metadatas[i:end]
        )
        print(f"Added batch {i} to {end} into ChromaDB...")

    print("Database build complete! Models and Vector DB are ready.")

if __name__ == "__main__":
    train_and_build_db()