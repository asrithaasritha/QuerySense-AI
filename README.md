# 🧠 QuerySense AI — Semantic Caching + Vector Search + Generative AI

QuerySense AI is an **AI-powered semantic query caching system** designed to improve the efficiency of AI-driven search systems.

Instead of relying on **exact text matching**, QuerySense AI uses **vector embeddings and clustering techniques** to detect semantic similarity between queries, enabling intelligent caching and reducing redundant AI computations.

The system integrates **vector databases, generative AI, clustering models, and visualization tools** to create a scalable and efficient AI retrieval pipeline.

---

# 🚀 Key Features

### Semantic Query Caching

Traditional caches rely on exact query matches. QuerySense AI uses **semantic embeddings** to detect similar queries even if they are phrased differently.

### Vector Search with ChromaDB

Queries are converted into **vector embeddings** and stored in **ChromaDB**, allowing efficient similarity search across documents.

### Generative AI Integration

The system integrates **Google Gemini API** to generate contextual answers based on retrieved documents.

### Query Clustering

A **Gaussian Mixture Model (GMM)** is used to group semantically similar queries into clusters, improving cache lookup efficiency.

### 3D Vector Visualization

Using **Principal Component Analysis (PCA)** and **Plotly**, the system visualizes semantic embeddings in a 3D vector space.

### Custom Knowledge Injection

Users can upload **PDF documents**, allowing the AI to perform **Retrieval Augmented Generation (RAG)** on custom data.

### System Telemetry

Real-time metrics such as:

* cache hits
* hit rate
* query count
* compute time saved

are displayed through the dashboard.

---

# 🏗 System Architecture

The system follows a **modular AI pipeline**.

```
User Query
   │
   ▼
Sentence Transformer (Embedding Generation)
   │
   ▼
Gaussian Mixture Model (Semantic Clustering)
   │
   ▼
Semantic Cache Lookup
   │
   ├── Cache Hit → Return Cached Response
   │
   └── Cache Miss
           │
           ▼
Vector Search (ChromaDB)
           │
           ▼
Context Retrieval
           │
           ▼
Gemini Generative AI
           │
           ▼
Final Response
```

This architecture allows the system to:

* reduce redundant AI computations
* improve response latency
* optimize API usage

---

# 🧰 Tech Stack

### Backend

* **FastAPI**
* Python

### Frontend

* **Streamlit**

### AI / Machine Learning

* Sentence Transformers
* Scikit-learn (Gaussian Mixture Model)
* PCA (Dimensionality Reduction)

### Vector Database

* **ChromaDB**

### Generative AI

* **Google Gemini API**

### Data Processing

* NumPy
* Pandas

### Visualization

* Plotly

### Document Processing

* PyPDF2

### Environment Management

* python-dotenv

### Containerization

* **Docker**

---

# 📂 Project Structure

```
QuerySense_AI
│
├── src
│   ├── main.py
│   ├── semantic_cache.py
│   └── __init__.py
│
├── models
│   └── trained_models.pkl
│
├── chroma_db
│   └── vector_database
│
├── app.py
├── requirements.txt
├── Dockerfile
├── .env
└── README.md
```

---

# ⚙️ Installation

Clone the repository:

```bash
git clone https://github.com/your-repo/querysense-ai.git
cd querysense-ai
```

Create a virtual environment:

```bash
python -m venv venv
```

Activate environment:

Windows

```bash
venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

---

# 🔑 Environment Variables

Create a `.env` file and add your Gemini API key:

```
GEMINI_API_KEY=your_api_key_here
```

---

# ▶️ Running the Application

### Start Backend (FastAPI)

```bash
uvicorn src.main:app --reload
```

Backend runs at:

```
http://127.0.0.1:8000
```

API documentation:

```
http://127.0.0.1:8000/docs
```

---

### Start Frontend (Streamlit)

```bash
streamlit run app.py
```

Frontend runs at:

```
http://localhost:8501
```

---

# 🐳 Docker Deployment

The backend service can also be deployed using Docker.

Build the container:

```bash
docker build -t querysense-ai .
```

Run the container:

```bash
docker run -p 8000:8000 querysense-ai
```

Docker ensures **consistent environment setup and portable deployment**.

---

# 📊 System Telemetry

The dashboard provides live metrics:

* Total Queries Processed
* Cache Hits
* Cache Hit Rate
* Compute Time Saved
* Vector Database Token Savings

These metrics help evaluate the effectiveness of the semantic caching system.

---

# 📈 3D Semantic Visualization

The system uses **Principal Component Analysis (PCA)** to reduce high-dimensional embeddings into **3D space**, allowing visualization of semantic clusters using **Plotly 3D scatter plots**.

This helps understand how queries are grouped based on meaning.

---

# 📄 Retrieval Augmented Generation (RAG)

Users can upload **PDF documents** which are processed using **PyPDF2**.

The extracted content is temporarily stored in session memory, allowing the AI to answer questions based on the uploaded document.

---

# 💡 Key Engineering Concepts

* Semantic Query Caching
* Vector Similarity Search
* Clustering-Based Query Grouping
* Retrieval Augmented Generation
* Real-time Telemetry Monitoring
* Scalable API Architecture

---

# 🎯 Future Improvements

* Redis-based distributed semantic cache
* GPU-accelerated embedding generation
* Multi-document RAG pipeline
* Kubernetes deployment
* Large-scale vector database indexing

---

# 👩‍💻 Author

**Asritha**
B.Tech Computer Science 2027 Batch.
Vellore Institute of Technology
AI Engineer Role Applicant

---

# 📌 Conclusion

QuerySense AI demonstrates how **semantic embeddings, clustering algorithms, vector databases, and generative AI can be combined to build efficient AI-powered retrieval systems**.

By introducing a **semantic caching layer**, the system reduces redundant LLM calls, improves response latency, and optimizes computational resources.

This architecture reflects how **modern AI search systems are designed for scalability, efficiency, and intelligent information retrieval**.

