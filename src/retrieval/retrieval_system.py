import json
import pickle
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from typing import List, Dict, Tuple, Optional
import networkx as nx

# -----------------------------
# CONFIG
# -----------------------------
GRAPH_PATH = r"C:\Users\Sujith Mani\OneDrive\Desktop\AmbedkarGPT\data\processed\knowledge_graph.pkl"
CHUNKS_PATH = r"C:\Users\Sujith Mani\OneDrive\Desktop\AmbedkarGPT\data\processed\chunks.json"

# Retrieval thresholds (from SemRAG paper)
TAU_ENTITY = 0.5      # τ_e: Entity similarity threshold (Equation 4)
TAU_DOCUMENT = 0.4    # τ_d: Document similarity threshold (Equation 4)
TOP_K_LOCAL = 5       # Top-K results for local search
TOP_K_GLOBAL = 3      # Top-K communities for global search
TOP_K_CHUNKS = 5      # Top-K chunks per community

# Embedding model (same as chunking)
EMBEDDING_MODEL = "all-MiniLM-L6-v2"

# -----------------------------
# LOAD RESOURCES
# -----------------------------
print("📦 Loading resources...")

# Load embedding model
embedding_model = SentenceTransformer(EMBEDDING_MODEL)
print(f"✅ Loaded embedding model: {EMBEDDING_MODEL}")

# Load knowledge graph
with open(GRAPH_PATH, "rb") as f:
    graph_data = pickle.load(f)
    G = graph_data["graph"]
    node_communities = graph_data["node_communities"]
    community_summaries = graph_data["community_summaries"]
print(f"✅ Loaded knowledge graph: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")

# Load chunks
with open(CHUNKS_PATH, "r", encoding="utf-8") as f:
    chunks_data = json.load(f)
    chunks = {chunk["id"]: chunk for chunk in chunks_data["chunks"]}
print(f"✅ Loaded {len(chunks)} chunks")

# -----------------------------
# PRE-COMPUTE EMBEDDINGS
# -----------------------------
print("\n🧮 Pre-computing embeddings...")

# Entity embeddings (node names)
entity_texts = list(G.nodes())
entity_embeddings = embedding_model.encode(entity_texts, show_progress_bar=True)
entity_to_embedding = {entity: emb for entity, emb in zip(entity_texts, entity_embeddings)}
print(f"✅ Computed {len(entity_to_embedding)} entity embeddings")

# Chunk embeddings
chunk_texts = [chunk["text"] for chunk in chunks.values()]
chunk_embeddings = embedding_model.encode(chunk_texts, show_progress_bar=True)
chunk_id_to_embedding = {chunk_id: emb for chunk_id, emb in zip(chunks.keys(), chunk_embeddings)}
print(f"✅ Computed {len(chunk_id_to_embedding)} chunk embeddings")

# Community embeddings (from summaries)
community_ids = list(community_summaries.keys())
community_texts = [community_summaries[cid]["summary"] for cid in community_ids]
community_embeddings = embedding_model.encode(community_texts, show_progress_bar=True)
community_to_embedding = {cid: emb for cid, emb in zip(community_ids, community_embeddings)}
print(f"✅ Computed {len(community_to_embedding)} community embeddings")

print("✅ All embeddings ready!\n")

# -----------------------------
# LOCAL GRAPH RAG SEARCH (Equation 4)
# -----------------------------
def local_graph_rag_search(
    query: str,
    history: Optional[str] = None,
    top_k: int = TOP_K_LOCAL,
    tau_e: float = TAU_ENTITY,
    tau_d: float = TAU_DOCUMENT
) -> List[Dict]:
    """
    Implement Equation 4 from SemRAG paper:
    D_retrieved = Top_k({v∈V, g∈G | sim(v, Q+H) > τ_e ∧ sim(g, v) > τ_d})
    
    Steps:
    1. Encode query (+ history if provided)
    2. Find entities with similarity > τ_e
    3. Find chunks related to those entities with similarity > τ_d
    4. Return top-K results
    """
    
    # Step 1: Encode query + history
    query_text = query if not history else f"{history} {query}"
    query_embedding = embedding_model.encode(query_text)
    
    # Step 2: Find relevant entities (sim(v, Q+H) > τ_e)
    relevant_entities = []
    for entity, entity_emb in entity_to_embedding.items():
        similarity = cosine_similarity([query_embedding], [entity_emb])[0][0]
        if similarity > tau_e:
            relevant_entities.append({
                "entity": entity,
                "similarity": float(similarity),
                "data": G.nodes[entity]
            })
    
    # Sort by similarity
    relevant_entities = sorted(relevant_entities, key=lambda x: x["similarity"], reverse=True)
    
    # Step 3: Find chunks related to these entities (sim(g, v) > τ_d)
    chunk_scores = {}
    
    for entity_info in relevant_entities:
        entity = entity_info["entity"]
        entity_chunks = G.nodes[entity].get("chunks", [])
        
        for chunk_id in entity_chunks:
            if chunk_id not in chunks:
                continue
                
            chunk_emb = chunk_id_to_embedding[chunk_id]
            
            # Calculate similarity between chunk and query
            chunk_sim = cosine_similarity([query_embedding], [chunk_emb])[0][0]
            
            if chunk_sim > tau_d:
                if chunk_id not in chunk_scores:
                    chunk_scores[chunk_id] = {
                        "chunk_id": chunk_id,
                        "text": chunks[chunk_id]["text"],
                        "similarity": float(chunk_sim),
                        "entities": [],
                        "source": "local"
                    }
                
                # Add entity to this chunk
                chunk_scores[chunk_id]["entities"].append({
                    "name": entity,
                    "type": G.nodes[entity].get("type", "UNKNOWN"),
                    "similarity": entity_info["similarity"]
                })
    
    # Step 4: Return top-K chunks
    results = sorted(chunk_scores.values(), key=lambda x: x["similarity"], reverse=True)[:top_k]
    
    return results

# -----------------------------
# GLOBAL GRAPH RAG SEARCH (Equation 5)
# -----------------------------
def global_graph_rag_search(
    query: str,
    top_k_communities: int = TOP_K_GLOBAL,
    top_k_chunks: int = TOP_K_CHUNKS
) -> List[Dict]:
    """
    Implement Equation 5 from SemRAG paper:
    D_retrieved = Top_k(⋃_{r∈R_Top-K(Q)} ⋃_{c_i∈C_r} (⋃_{p_j∈c_i} (p_j, score(p_j, Q))), score(p_j, Q))
    
    Steps:
    1. Find top-K communities relevant to query
    2. Extract chunks from those communities
    3. Score each chunk against query
    4. Return top-K chunks based on scores
    """
    
    # Step 1: Encode query
    query_embedding = embedding_model.encode(query)
    
    # Find top-K relevant communities
    community_scores = []
    for comm_id, comm_emb in community_to_embedding.items():
        similarity = cosine_similarity([query_embedding], [comm_emb])[0][0]
        community_scores.append({
            "community_id": comm_id,
            "similarity": float(similarity),
            "summary": community_summaries[comm_id]["summary"],
            "size": community_summaries[comm_id]["size"]
        })
    
    # Sort and get top-K communities
    top_communities = sorted(community_scores, key=lambda x: x["similarity"], reverse=True)[:top_k_communities]
    
    # Step 2 & 3: Extract and score chunks from top communities
    chunk_scores = {}
    
    for comm_info in top_communities:
        comm_id = comm_info["community_id"]
        chunk_ids = community_summaries[comm_id]["chunk_ids"]
        
        for chunk_id in chunk_ids:
            if chunk_id not in chunks or chunk_id not in chunk_id_to_embedding:
                continue
            
            chunk_emb = chunk_id_to_embedding[chunk_id]
            
            # Score chunk against query
            chunk_sim = cosine_similarity([query_embedding], [chunk_emb])[0][0]
            
            if chunk_id not in chunk_scores or chunk_sim > chunk_scores[chunk_id]["similarity"]:
                chunk_scores[chunk_id] = {
                    "chunk_id": chunk_id,
                    "text": chunks[chunk_id]["text"],
                    "similarity": float(chunk_sim),
                    "community": {
                        "id": comm_id,
                        "summary": comm_info["summary"],
                        "similarity": comm_info["similarity"]
                    },
                    "source": "global"
                }
    
    # Step 4: Return top-K chunks
    results = sorted(chunk_scores.values(), key=lambda x: x["similarity"], reverse=True)[:top_k_chunks]
    
    return results

# -----------------------------
# HYBRID SEARCH (Combine Local + Global)
# -----------------------------
def hybrid_search(
    query: str,
    history: Optional[str] = None,
    use_local: bool = True,
    use_global: bool = True,
    top_k: int = 5
) -> Dict:
    """
    Combine local and global search results
    """
    results = {
        "query": query,
        "local_results": [],
        "global_results": [],
        "combined_results": []
    }
    
    # Run local search
    if use_local:
        results["local_results"] = local_graph_rag_search(query, history)
    
    # Run global search
    if use_global:
        results["global_results"] = global_graph_rag_search(query)
    
    # Combine and deduplicate
    seen_chunks = set()
    combined = []
    
    # Add local results first (usually more precise)
    for result in results["local_results"]:
        if result["chunk_id"] not in seen_chunks:
            combined.append(result)
            seen_chunks.add(result["chunk_id"])
    
    # Add global results
    for result in results["global_results"]:
        if result["chunk_id"] not in seen_chunks:
            combined.append(result)
            seen_chunks.add(result["chunk_id"])
    
    # Sort by similarity and take top-K
    combined = sorted(combined, key=lambda x: x["similarity"], reverse=True)[:top_k]
    results["combined_results"] = combined
    
    return results

# -----------------------------
# DEMO / TESTING
# -----------------------------
def demo_retrieval():
    """
    Demo the retrieval system with sample queries
    """
    print("=" * 70)
    print(" SemRAG Retrieval System Demo")
    print("=" * 70)
    
    # Sample queries about Dr. B.R. Ambedkar
    sample_queries = [
        "What did Ambedkar say about untouchability?",
        "What were Ambedkar's views on the caste system?",
        "Tell me about Ambedkar's role in drafting the Constitution",
        "What did Ambedkar believe about social reform?",
        "What were Ambedkar's thoughts on Buddhism?"
    ]
    
    for i, query in enumerate(sample_queries, 1):
        print(f"\n{'=' * 70}")
        print(f"Query {i}: {query}")
        print('=' * 70)
        
        # Run hybrid search
        results = hybrid_search(query, top_k=3)
        
        print(f"\n📊 Results Summary:")
        print(f"   Local results: {len(results['local_results'])}")
        print(f"   Global results: {len(results['global_results'])}")
        print(f"   Combined (top-3): {len(results['combined_results'])}")
        
        print(f"\n🔍 Top Retrieved Chunks:")
        for idx, result in enumerate(results["combined_results"], 1):
            print(f"\n   [{idx}] Chunk {result['chunk_id']} (Similarity: {result['similarity']:.3f}) [{result['source'].upper()}]")
            
            # Show preview
            preview = result["text"][:200] + "..." if len(result["text"]) > 200 else result["text"]
            print(f"       Preview: {preview}")
            
            # Show entities (if local search)
            if "entities" in result and result["entities"]:
                entities = [f"{e['name']} ({e['type']})" for e in result["entities"][:3]]
                print(f"       Entities: {', '.join(entities)}")
            
            # Show community (if global search)
            if "community" in result:
                print(f"       Community: {result['community']['summary'][:100]}...")
        
        print()
    
    print("=" * 70)
    print("✨ Demo completed!")
    print("=" * 70)

# -----------------------------
# INTERACTIVE MODE
# -----------------------------
def interactive_mode():
    """
    Interactive retrieval mode for testing
    """
    print("=" * 70)
    print(" SemRAG Interactive Retrieval")
    print("=" * 70)
    print("\nEnter your questions about Dr. B.R. Ambedkar's works")
    print("Type 'quit' to exit\n")
    
    while True:
        query = input("🔍 Your question: ").strip()
        
        if query.lower() in ['quit', 'exit', 'q']:
            print("👋 Goodbye!")
            break
        
        if not query:
            continue
        
        print(f"\n⚡ Searching for: '{query}'")
        
        # Run hybrid search
        results = hybrid_search(query, top_k=3)
        
        print(f"\n📊 Found {len(results['combined_results'])} relevant chunks:\n")
        
        for idx, result in enumerate(results["combined_results"], 1):
            print(f"[{idx}] Chunk {result['chunk_id']} (Score: {result['similarity']:.3f}) [{result['source'].upper()}]")
            print(f"    {result['text'][:300]}...")
            print()

# -----------------------------
# MAIN
# -----------------------------
if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1 and sys.argv[1] == "--interactive":
        # Interactive mode
        interactive_mode()
    else:
        # Run demo
        demo_retrieval()
        
        print("\n💡 Tip: Run with --interactive flag for interactive mode:")
        print("   python src/retrieval/retrieval_system.py --interactive")