import streamlit as st
import sys
import os
from datetime import datetime

# Add src directory to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

try:
    from llm.answer_generator import AnswerGenerator
    from retrieval.retrieval_system import hybrid_search
    SYSTEM_READY = True
except Exception as e:
    SYSTEM_READY = False
    ERROR_MSG = str(e)

# -----------------------------
# PAGE CONFIG
# -----------------------------
st.set_page_config(
    page_title="AmbedkarGPT - Semantic RAG System",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded"
)

# -----------------------------
# CUSTOM CSS
# -----------------------------
st.markdown("""
<style>
    /* Main theme */
    .main {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    }
    
    /* Title styling */
    .title-container {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 2rem;
        border-radius: 15px;
        text-align: center;
        margin-bottom: 2rem;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
    }
    
    .main-title {
        color: white;
        font-size: 3rem;
        font-weight: bold;
        margin: 0;
        text-shadow: 2px 2px 4px rgba(0,0,0,0.2);
    }
    
    .subtitle {
        color: #f0f0f0;
        font-size: 1.2rem;
        margin-top: 0.5rem;
    }
    
    /* Answer box */
    .answer-box {
        background: white;
        padding: 1.5rem;
        border-radius: 10px;
        border-left: 5px solid #667eea;
        margin: 1rem 0;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
    }
    
    /* Source cards */
    .source-card {
        background: #f8f9fa;
        padding: 1rem;
        border-radius: 8px;
        margin: 0.5rem 0;
        border-left: 3px solid #764ba2;
    }
    
    /* Stats */
    .stat-card {
        background: white;
        padding: 1rem;
        border-radius: 10px;
        text-align: center;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
    }
    
    .stat-number {
        font-size: 2rem;
        font-weight: bold;
        color: #667eea;
    }
    
    .stat-label {
        color: #666;
        font-size: 0.9rem;
    }
    
    /* Buttons */
    .stButton>button {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        border: none;
        border-radius: 8px;
        padding: 0.5rem 2rem;
        font-weight: bold;
        transition: transform 0.2s;
    }
    
    .stButton>button:hover {
        transform: translateY(-2px);
        box-shadow: 0 4px 8px rgba(0,0,0,0.2);
    }
    
    /* Sidebar */
    .css-1d391kg {
        background: #f8f9fa;
    }
    
    /* Info boxes */
    .info-box {
        background: #e7f3ff;
        padding: 1rem;
        border-radius: 8px;
        border-left: 4px solid #2196F3;
        margin: 1rem 0;
    }
    
    /* Success boxes */
    .success-box {
        background: #e8f5e9;
        padding: 1rem;
        border-radius: 8px;
        border-left: 4px solid #4CAF50;
        margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)

# -----------------------------
# INITIALIZE SESSION STATE
# -----------------------------
if 'messages' not in st.session_state:
    st.session_state.messages = []

if 'answer_generator' not in st.session_state and SYSTEM_READY:
    try:
        st.session_state.answer_generator = AnswerGenerator()
    except Exception as e:
        st.session_state.answer_generator = None
        SYSTEM_READY = False
        ERROR_MSG = str(e)

# -----------------------------
# HEADER
# -----------------------------
st.markdown("""
<div class="title-container">
    <h1 class="main-title">📚 AmbedkarGPT</h1>
    <p class="subtitle">Semantic RAG System for Dr. B.R. Ambedkar's Works</p>
    <p class="subtitle" style="font-size: 0.9rem;">Powered by SemRAG, Knowledge Graphs & LLaMA 3</p>
</div>
""", unsafe_allow_html=True)

# -----------------------------
# SIDEBAR
# -----------------------------
with st.sidebar:
    st.markdown("### ⚙️ Settings")
    
    # Search mode
    search_mode = st.selectbox(
        "Search Mode",
        ["Hybrid (Recommended)", "Local Search", "Global Search"],
        help="Hybrid combines both local (entity-focused) and global (theme-focused) search"
    )
    
    # Advanced settings
    with st.expander("🔧 Advanced Settings"):
        temperature = st.slider(
            "Temperature",
            min_value=0.0,
            max_value=1.0,
            value=0.7,
            step=0.1,
            help="Higher = more creative, Lower = more focused"
        )
        
        max_tokens = st.slider(
            "Max Response Length",
            min_value=200,
            max_value=1000,
            value=500,
            step=100,
            help="Maximum length of generated answer"
        )
        
        top_k = st.slider(
            "Number of Sources",
            min_value=1,
            max_value=10,
            value=5,
            help="Number of text chunks to retrieve"
        )
    
    st.markdown("---")
    
    # System info
    st.markdown("### 📊 System Info")
    
    if SYSTEM_READY:
        st.markdown("""
        <div class="success-box">
            ✅ System Ready<br>
            🤖 Model: LLaMA 3 (8B)<br>
            🔍 Search: Active<br>
            📈 Graph: Loaded
        </div>
        """, unsafe_allow_html=True)
    else:
        st.error(f"❌ System Error: {ERROR_MSG}")
    
    st.markdown("---")
    
    # Sample questions
    st.markdown("### 💡 Sample Questions")
    
    sample_questions = [
        "What did Ambedkar say about untouchability?",
        "What was Ambedkar's role in the Constitution?",
        "What were Ambedkar's views on caste system?",
        "Tell me about Ambedkar and Buddhism",
        "What did Ambedkar believe about social reform?"
    ]
    
    for question in sample_questions:
        if st.button(question, key=question, use_container_width=True):
            st.session_state.current_query = question
    
    st.markdown("---")
    
    # Clear history
    if st.button("🗑️ Clear History", use_container_width=True):
        st.session_state.messages = []
        st.rerun()
    
    st.markdown("---")
    
    # About
    with st.expander("ℹ️ About"):
        st.markdown("""
        **AmbedkarGPT** uses:
        - ✅ Semantic Chunking
        - ✅ Knowledge Graphs
        - ✅ Community Detection
        - ✅ Hybrid RAG Search
        - ✅ LLaMA 3 (8B)
        
        Built with SemRAG architecture for accurate question-answering about Dr. B.R. Ambedkar's works.
        """)

# -----------------------------
# MAIN CONTENT
# -----------------------------

if not SYSTEM_READY:
    st.error("⚠️ System not ready. Please check the configuration.")
    st.info("Make sure all files are in place:\n- knowledge_graph.pkl\n- chunks.json\n- Ollama running with llama3:8b")
    st.stop()

# Display chat history
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        
        if message["role"] == "assistant" and "sources" in message:
            with st.expander(f"📚 View {len(message['sources'])} Sources"):
                for idx, source in enumerate(message["sources"], 1):
                    st.markdown(f"""
                    <div class="source-card">
                        <strong>Source {idx}</strong> (Chunk {source['chunk_id']}, Score: {source['similarity']:.3f})<br>
                        <em>{source['text']}</em>
                    </div>
                    """, unsafe_allow_html=True)

# Query input
if prompt := st.chat_input("Ask a question about Dr. B.R. Ambedkar's works..."):
    # Add user message
    st.session_state.messages.append({"role": "user", "content": prompt})
    
    with st.chat_message("user"):
        st.markdown(prompt)
    
    # Generate response
    with st.chat_message("assistant"):
        with st.spinner("🔍 Searching knowledge graph..."):
            try:
                # Determine search method
                if search_mode == "Local Search":
                    result = st.session_state.answer_generator.generate_with_local_search(prompt)
                elif search_mode == "Global Search":
                    result = st.session_state.answer_generator.generate_with_global_search(prompt)
                else:  # Hybrid
                    result = st.session_state.answer_generator.generate_with_hybrid_search(prompt)
                
                # Display answer
                st.markdown(f"""
                <div class="answer-box">
                    {result['answer']}
                </div>
                """, unsafe_allow_html=True)
                
                # Show sources
                if result.get('sources'):
                    with st.expander(f"📚 View {len(result['sources'])} Sources"):
                        for idx, source in enumerate(result['sources'], 1):
                            st.markdown(f"""
                            <div class="source-card">
                                <strong>Source {idx}</strong> (Chunk {source['chunk_id']}, Similarity: {source['similarity']:.3f}, Type: {source['source_type'].upper()})<br>
                                <em>{source['text']}</em>
                            </div>
                            """, unsafe_allow_html=True)
                
                # Show entities (if available)
                if result.get('entities'):
                    st.markdown("**🏷️ Key Entities:** " + ", ".join(result['entities']))
                
                # Add to history
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": result['answer'],
                    "sources": result.get('sources', [])
                })
                
            except Exception as e:
                error_msg = f"❌ Error: {str(e)}"
                st.error(error_msg)
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": error_msg
                })

# Handle sample question click
if hasattr(st.session_state, 'current_query'):
    st.session_state.messages.append({"role": "user", "content": st.session_state.current_query})
    del st.session_state.current_query
    st.rerun()

# -----------------------------
# FOOTER
# -----------------------------
st.markdown("---")
col1, col2, col3 = st.columns(3)

with col1:
    st.markdown("""
    <div class="stat-card">
        <div class="stat-number">📚</div>
        <div class="stat-label">Semantic RAG</div>
    </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown("""
    <div class="stat-card">
        <div class="stat-number">🧠</div>
        <div class="stat-label">Knowledge Graph</div>
    </div>
    """, unsafe_allow_html=True)

with col3:
    st.markdown("""
    <div class="stat-card">
        <div class="stat-number">🤖</div>
        <div class="stat-label">LLaMA 3 (8B)</div>
    </div>
    """, unsafe_allow_html=True)