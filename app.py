import os
import streamlit as st
import requests
import google.generativeai as genai
from dotenv import load_dotenv
import plotly.express as px
import pandas as pd
from sklearn.decomposition import PCA
import chromadb
import PyPDF2
load_dotenv()
st.set_page_config(page_title="QuerySense AI", page_icon="🧠", layout="wide")
st.title("🧠 QuerySense AI: Enterprise Edition")
st.caption("First-Principles Semantic Cache + Generative AI + Vector Analytics")
if "total_time_saved" not in st.session_state:
    st.session_state.total_time_saved = 0.0
if "tokens_saved" not in st.session_state:
    st.session_state.tokens_saved = 0
if "messages" not in st.session_state:
    st.session_state.messages = []
if "temp_pdf_context" not in st.session_state:
    st.session_state.temp_pdf_context = ""
api_key = os.getenv("GEMINI_API_KEY")
if api_key:
    genai.configure(api_key=api_key)
with st.sidebar:
    st.markdown("### 📈 System Telemetry")
    try:
        stats = requests.get("http://127.0.0.1:8000/cache/stats").json()
        col1, col2 = st.columns(2)
        col1.metric("Queries", stats["queries_processed"])
        col2.metric("Cache Hits", stats["cache_hits"])
        st.metric("Hit Rate", f"{stats['hit_rate_percentage']}%")
    except:
        st.error("Backend API Offline")
        
    st.divider()
    st.markdown("### 💰 ROI Tracker")
    st.metric("Compute Time Saved", f"{round(st.session_state.total_time_saved, 2)} sec")
    st.metric("Vector DB Tokens Saved", st.session_state.tokens_saved)
    
    if st.button("Clear Chat History"):
        st.session_state.messages = []
        st.rerun()
tab1, tab2, tab3 = st.tabs(["💬 Neural Chat", "🌌 3D Vector Space", "📄 Bring Your Own Data"])

with tab1:
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if "metrics" in msg:
                st.caption(msg["metrics"])
    if query := st.chat_input("Ask a question about sports, tech, politics..."):
        with st.chat_message("user"):
            st.markdown(query)
        st.session_state.messages.append({"role": "user", "content": query})
        
        with st.chat_message("assistant"):
            with st.spinner("Navigating Vector Space..."):
                try:
                    if st.session_state.temp_pdf_context:
                        raw_text = st.session_state.temp_pdf_context
                        data = {"status": "pdf_override", "similarity": "N/A", "processing_time_seconds": 0.05, "cluster_id": "Custom"}
                    else:
                        response = requests.post("http://127.0.0.1:8000/query", json={"query": query})
                        data = response.json()
                        raw_text = data["result"]

                    if api_key:
                        model = genai.GenerativeModel('gemini-2.5-flash')
                        prompt = f"You are an AI assistant. Answer the user's query: '{query}' using ONLY the following context. If the context doesn't contain the answer, say so.\n\nContext: {raw_text}"
                        final_answer = model.generate_content(prompt).text
                    else:
                        final_answer = f"*(⚠️ API key missing. Displaying raw text:)*\n\n> {raw_text}"
                    
                    st.markdown(final_answer)
                    
                    with st.expander("👀 Peek at the Raw Context Document"):
                        st.text(raw_text[:2000] + "..." if len(raw_text) > 2000 else raw_text)
                    if data["status"] == "hit":
                        metrics_text = f"⚡ CACHE HIT (Sim: {data['similarity']}) | ⏱️ {data['processing_time_seconds']}s | 🗂️ Cluster {data['cluster_id']}"
                        time_saved = max(0, 0.8 - data['processing_time_seconds'])
                        st.session_state.total_time_saved += time_saved
                        st.session_state.tokens_saved += 150
                    elif data["status"] == "pdf_override":
                        metrics_text = f"📄 CUSTOM DOCUMENT RAG | ⏱️ 0.05s | 🗂️ Session Memory"
                    else:
                        metrics_text = f"🔍 CACHE MISS (Main DB) | ⏱️ {data['processing_time_seconds']}s | 🗂️ Cluster {data['cluster_id']}"
                    
                    st.caption(metrics_text)
                    st.session_state.messages.append({"role": "assistant", "content": final_answer, "metrics": metrics_text})
                    
                except Exception as e:
                    st.error(f"System Error: {str(e)}")

with tab2:
    st.markdown("### The Semantic Cache Galaxy")
    st.write("This graph uses Principal Component Analysis (PCA) to crush your 384-dimensional text embeddings into 3D space. You are looking at the mathematical 'brain' of the GMM clusters.")
    
    try:
        raw_response = requests.get("http://127.0.0.1:8000/cache/data")
        if raw_response.status_code != 200:
            st.error(f"🚨 API CRASHED! Status Code: {raw_response.status_code}")
            st.error(f"CRASH DETAILS: {raw_response.text}")
        else:
            response = raw_response.json()
            
            if response.get("status") == "success":
                cache_data = response["data"]
                
                if cache_data and cache_data['embeddings'] and len(cache_data['embeddings']) >= 3:
                    pca = PCA(n_components=3)
                    reduced_vectors = pca.fit_transform(cache_data['embeddings'])
                    
                    df = pd.DataFrame({
                        'X': reduced_vectors[:, 0],
                        'Y': reduced_vectors[:, 1],
                        'Z': reduced_vectors[:, 2],
                        'Cluster': [str(m.get('cluster_id', 'Unknown')) for m in cache_data['metadatas']],
                        'Query': [m.get('original_query', 'Stored Document') for m in cache_data['metadatas']]
                    })
                    
                    fig = px.scatter_3d(df, x='X', y='Y', z='Z', color='Cluster', hover_name='Query', 
                                        title="Live Memory Clusters", template="plotly_dark")
                    st.plotly_chart(fig, use_container_width=True)
                else:
                    st.info("Ask at least 3 distinct questions in the Neural Chat to generate enough vector data for the 3D Galaxy!")
            else:
                st.warning(f"API Error: {response.get('message')}")
    except Exception as e:
        st.error(f"SYSTEM ERROR DETAILS: {str(e)}")
with tab3:
    st.markdown("### Inject Custom Knowledge")
    st.write("Upload a PDF to instantly override the 1990s news database. The AI will read your document and perform RAG strictly over its contents for this session.")
    
    uploaded_file = st.file_uploader("Upload a PDF file", type=["pdf"])
    
    if uploaded_file is not None:
        with st.spinner("Extracting text from PDF..."):
            pdf_reader = PyPDF2.PdfReader(uploaded_file)
            extracted_text = ""
            for page in pdf_reader.pages:
                extracted_text += page.extract_text() + "\n"
            
            st.session_state.temp_pdf_context = extracted_text
            st.success("✅ Document shredded and injected into Session Memory! Go to the Neural Chat tab and ask questions about it.")
    else:
        st.session_state.temp_pdf_context = ""