import json
import pickle
import spacy
import networkx as nx
from collections import defaultdict
import igraph as ig
import leidenalg
import time

# For LLM integration with Ollama
try:
    import ollama
    OLLAMA_AVAILABLE = True
    print("✅ Ollama library imported successfully")
except ImportError:
    OLLAMA_AVAILABLE = False
    print("❌ Ollama not installed. Run: pip install ollama")
    exit(1)

# -----------------------------
# CONFIG - Optimized for llama3:8b
# -----------------------------
CHUNKS_PATH = r"C:\Users\Sujith Mani\OneDrive\Desktop\AmbedkarGPT\data\processed\chunks.json"
GRAPH_OUTPUT_PATH = r"C:\Users\Sujith Mani\OneDrive\Desktop\AmbedkarGPT\data\processed\knowledge_graph.pkl"
COMMUNITIES_OUTPUT_PATH = r"C:\Users\Sujith Mani\OneDrive\Desktop\AmbedkarGPT\data\processed\communities.json"

# Ollama Configuration
LLM_MODEL = "llama3:8b"  # Your installed model
LLM_TEMPERATURE = 0.3    # Lower = more focused summaries
LLM_MAX_TOKENS = 150     # Reduced for faster generation (was 300)
SKIP_LLM_SUMMARIES = False  # Set to True to skip LLM summaries (saves 30-60s)

# Entity types to extract from Ambedkar's works
ENTITY_TYPES = {
    "PERSON",    # People mentioned (Ambedkar, Gandhi, etc.)
    "ORG",       # Organizations (Congress, Government, etc.)
    "GPE",       # Geographic/Political entities (India, Britain, etc.)
    "EVENT",     # Historical events
    "LAW",       # Legal concepts and laws
    "NORP",      # Nationalities, religious/political groups
    "DATE",      # Important dates
    "FAC"        # Facilities (buildings, institutions)
}

# -----------------------------
# VERIFY OLLAMA CONNECTION
# -----------------------------
def verify_ollama_connection():
    """Check if Ollama is running and model is available"""
    print("\n🔍 Verifying Ollama connection...")
    try:
        # List available models
        models = ollama.list()
        model_names = [m['name'] for m in models['models']]
        
        if LLM_MODEL in model_names:
            print(f"✅ Model '{LLM_MODEL}' is available")
            return True
        else:
            print(f"❌ Model '{LLM_MODEL}' not found")
            print(f"Available models: {model_names}")
            print(f"\nRun: ollama pull {LLM_MODEL}")
            return False
    except Exception as e:
        print(f"❌ Cannot connect to Ollama: {e}")
        print("Make sure Ollama is running!")
        return False

# -----------------------------
# LOAD SPACY MODEL
# -----------------------------
print("📦 Loading spaCy model...")
try:
    nlp = spacy.load("en_core_web_sm")
    print("✅ spaCy model loaded")
except OSError:
    print("❌ spaCy model not found. Installing...")
    import subprocess
    subprocess.run(["pip", "install", "https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.7.1/en_core_web_sm-3.7.1-py3-none-any.whl"])
    nlp = spacy.load("en_core_web_sm")
    print("✅ spaCy model loaded")

# -----------------------------
# STEP 1: LOAD CHUNKS
# -----------------------------
def load_chunks(chunks_path):
    """Load semantic chunks from JSON"""
    with open(chunks_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data["chunks"]

# -----------------------------
# STEP 2: ENTITY EXTRACTION
# -----------------------------
def extract_entities(chunk_text, chunk_id):
    """
    Extract named entities from chunk using spaCy NER
    Returns: List of entity dictionaries
    """
    doc = nlp(chunk_text)
    entities = []
    
    for ent in doc.ents:
        if ent.label_ in ENTITY_TYPES:
            # Normalize entity text
            entity_text = ent.text.strip().lower()
            # Filter out very short entities (likely noise)
            if len(entity_text) > 2:
                entities.append({
                    "text": entity_text,
                    "type": ent.label_,
                    "chunk_id": chunk_id,
                    "original": ent.text
                })
    
    return entities

# -----------------------------
# STEP 3: RELATIONSHIP EXTRACTION
# -----------------------------
def extract_relationships(chunk_text, entities_in_chunk):
    """
    Extract relationships between entities using:
    1. Dependency parsing (subject-verb-object patterns)
    2. Co-occurrence (entities appearing together)
    """
    doc = nlp(chunk_text)
    relationships = []
    
    # Method 1: Extract subject-verb-object patterns
    for token in doc:
        if token.pos_ == "VERB":
            subjects = [child for child in token.children if child.dep_ in ("nsubj", "nsubjpass")]
            objects = [child for child in token.children if child.dep_ in ("dobj", "pobj", "attr")]
            
            for subj in subjects:
                for obj in objects:
                    subj_ent = None
                    obj_ent = None
                    
                    # Find entities containing these tokens
                    for ent in doc.ents:
                        if ent.label_ not in ENTITY_TYPES:
                            continue
                        if subj.i >= ent.start and subj.i < ent.end:
                            subj_ent = ent.text.strip().lower()
                        if obj.i >= ent.start and obj.i < ent.end:
                            obj_ent = ent.text.strip().lower()
                    
                    if subj_ent and obj_ent and subj_ent != obj_ent:
                        relationships.append({
                            "source": subj_ent,
                            "relation": token.lemma_,
                            "target": obj_ent
                        })
    
    # Method 2: Co-occurrence relationships (entities in same chunk)
    if len(entities_in_chunk) > 1:
        for i in range(len(entities_in_chunk)):
            for j in range(i + 1, len(entities_in_chunk)):
                if entities_in_chunk[i]["text"] != entities_in_chunk[j]["text"]:
                    relationships.append({
                        "source": entities_in_chunk[i]["text"],
                        "relation": "related_to",
                        "target": entities_in_chunk[j]["text"]
                    })
    
    return relationships

# -----------------------------
# STEP 4: BUILD KNOWLEDGE GRAPH
# -----------------------------
def build_knowledge_graph(chunks):
    """
    Build NetworkX graph from chunks
    Nodes = entities, Edges = relationships
    """
    print("\n🔍 Extracting entities and relationships...")
    
    G = nx.Graph()
    all_entities = []
    all_relationships = []
    
    # Track entity metadata
    entity_metadata = defaultdict(lambda: {
        "type": None,
        "chunks": [],
        "count": 0
    })
    
    for chunk in chunks:
        chunk_id = chunk["id"]
        chunk_text = chunk["text"]
        
        # Extract entities
        entities = extract_entities(chunk_text, chunk_id)
        all_entities.extend(entities)
        
        # Update metadata
        for ent in entities:
            entity_metadata[ent["text"]]["type"] = ent["type"]
            entity_metadata[ent["text"]]["chunks"].append(chunk_id)
            entity_metadata[ent["text"]]["count"] += 1
        
        # Extract relationships
        relationships = extract_relationships(chunk_text, entities)
        all_relationships.extend(relationships)
        
        if (chunk_id + 1) % 50 == 0:
            print(f"   Processed {chunk_id + 1}/{len(chunks)} chunks...")
    
    print(f"\n✅ Extracted {len(set(e['text'] for e in all_entities))} unique entities")
    print(f"✅ Extracted {len(all_relationships)} relationships")
    
    # Add nodes (entities)
    print("\n🔗 Building graph structure...")
    for entity_text, metadata in entity_metadata.items():
        G.add_node(
            entity_text,
            type=metadata["type"],
            chunks=metadata["chunks"],
            count=metadata["count"]
        )
    
    # Add edges (relationships)
    edge_weights = defaultdict(int)
    edge_relations = defaultdict(list)
    
    for rel in all_relationships:
        source, target = rel["source"], rel["target"]
        if source in entity_metadata and target in entity_metadata:
            edge = (source, target)
            edge_weights[edge] += 1
            edge_relations[edge].append(rel["relation"])
    
    for (source, target), weight in edge_weights.items():
        G.add_edge(
            source, 
            target, 
            weight=weight,
            relations=list(set(edge_relations[(source, target)]))  # Unique relations
        )
    
    print(f"✅ Graph built: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")
    
    return G, entity_metadata

# -----------------------------
# STEP 5: COMMUNITY DETECTION (Leiden Algorithm)
# -----------------------------
def detect_communities(G):
    """
    Apply Leiden algorithm for community detection
    Returns: Dictionary mapping node -> community_id
    """
    print("\n🏘️ Detecting communities using Leiden algorithm...")
    
    if G.number_of_nodes() == 0:
        print("⚠️ Graph is empty, skipping community detection")
        return {}
    
    # Convert NetworkX to igraph
    node_to_idx = {node: idx for idx, node in enumerate(G.nodes())}
    idx_to_node = {idx: node for node, idx in node_to_idx.items()}
    
    # Create igraph
    ig_graph = ig.Graph()
    ig_graph.add_vertices(len(G.nodes()))
    
    # Add edges with weights
    edges = []
    weights = []
    for u, v, data in G.edges(data=True):
        edges.append((node_to_idx[u], node_to_idx[v]))
        weights.append(data.get("weight", 1))
    
    if edges:
        ig_graph.add_edges(edges)
        
        # Run Leiden algorithm
        partition = leidenalg.find_partition(
            ig_graph,
            leidenalg.ModularityVertexPartition,
            weights=weights,
            seed=42  # For reproducibility
        )
        
        # Map back to node names
        node_communities = {}
        for idx, community_id in enumerate(partition.membership):
            node = idx_to_node[idx]
            node_communities[node] = community_id
        
        num_communities = len(set(partition.membership))
        print(f"✅ Detected {num_communities} communities")
    else:
        print("⚠️ No edges found, creating single community")
        node_communities = {node: 0 for node in G.nodes()}
    
    return node_communities

# -----------------------------
# STEP 6: GENERATE COMMUNITY SUMMARIES (Using llama3:8b)
# -----------------------------
def generate_community_summary(community_nodes, G, community_id):
    """
    Generate summary for a community using llama3:8b
    Implements Equation (3) from SemRAG paper
    """
    # Quick fallback if LLM is disabled
    if not OLLAMA_AVAILABLE or SKIP_LLM_SUMMARIES:
        community_nodes_list = sorted(
            list(community_nodes),
            key=lambda n: G.nodes[n].get('count', 0),
            reverse=True
        )
        top_entities = ", ".join([n.title() for n in community_nodes_list[:5]])
        return f"This community focuses on {top_entities} and related concepts."
    
    # Convert set to list and sort by frequency (most mentioned first)
    community_nodes_list = sorted(
        list(community_nodes),
        key=lambda n: G.nodes[n].get('count', 0),
        reverse=True
    )
    
    # Gather top entities with their types and frequencies (reduced to 8 for speed)
    entity_descriptions = []
    for node in community_nodes_list[:8]:  # Reduced from 15
        node_data = G.nodes[node]
        entity_type = node_data.get('type', 'ENTITY')
        count = node_data.get('count', 0)
        entity_descriptions.append(
            f"• {node.title()} ({entity_type}): {count}x"
        )
    
    # Gather key relationships within this community (reduced to 5)
    relationships = []
    edge_count = 0
    for u, v, data in G.edges(community_nodes_list, data=True):
        if edge_count >= 5:  # Limit to 5 relationships for speed
            break
        if u in community_nodes_list and v in community_nodes_list:
            relations = data.get('relations', [])
            if relations:
                rel = relations[0] if relations else "related_to"
                relationships.append(f"• {u.title()} → {rel} → {v.title()}")
                edge_count += 1
    
    # Shorter, more focused prompt for speed
    prompt = f"""Summarize this community from Dr. B.R. Ambedkar's work in 1-2 sentences:

Entities: {', '.join([node.title() for node in community_nodes_list[:6]])}

Main theme:"""
    
    try:
        # Call Ollama with faster parameters
        response = ollama.generate(
            model=LLM_MODEL,
            prompt=prompt,
            options={
                'temperature': LLM_TEMPERATURE,
                'num_predict': LLM_MAX_TOKENS,
                'top_p': 0.9,
                'top_k': 40
            }
        )
        
        summary = response['response'].strip()
        return summary if summary else f"Community about {community_nodes_list[0].title()} and related topics."
        
    except Exception as e:
        print(f"⚠️ Error: {e}")
        top_entities = ", ".join([n.title() for n in community_nodes_list[:5]])
        return f"This community focuses on {top_entities}."

def generate_all_community_summaries(G, node_communities, chunks):
    """
    Generate summaries for all communities using llama3:8b
    """
    if SKIP_LLM_SUMMARIES:
        print("\n⚡ Skipping LLM summaries (SKIP_LLM_SUMMARIES=True)")
    else:
        print("\n📝 Generating community summaries with llama3:8b...")
        print(f"   Model: {LLM_MODEL} (Max tokens: {LLM_MAX_TOKENS})")
    
    # Group nodes by community
    communities = defaultdict(list)
    for node, comm_id in node_communities.items():
        communities[comm_id].append(node)
    
    # Sort communities by size (largest first)
    sorted_communities = sorted(communities.items(), key=lambda x: len(x[1]), reverse=True)
    
    community_summaries = {}
    total_time = 0
    
    for idx, (comm_id, nodes) in enumerate(sorted_communities, 1):
        start_time = time.time()
        
        if not SKIP_LLM_SUMMARIES:
            print(f"   [{idx}/{len(sorted_communities)}] Community {comm_id} ({len(nodes)} entities)...", end=" ", flush=True)
        
        summary = generate_community_summary(set(nodes), G, comm_id)
        
        # Get relevant chunks for this community
        relevant_chunks = set()
        for node in nodes:
            if node in G.nodes():
                relevant_chunks.update(G.nodes[node].get("chunks", []))
        
        community_summaries[comm_id] = {
            "id": comm_id,
            "size": len(nodes),
            "entities": sorted(nodes, key=lambda n: G.nodes[n].get('count', 0), reverse=True)[:30],
            "summary": summary,
            "chunk_ids": sorted(list(relevant_chunks))
        }
        
        elapsed = time.time() - start_time
        total_time += elapsed
        
        if not SKIP_LLM_SUMMARIES:
            print(f"✓ ({elapsed:.1f}s)")
    
    if not SKIP_LLM_SUMMARIES:
        print(f"✅ Generated {len(community_summaries)} summaries in {total_time:.1f}s")
    else:
        print(f"✅ Created {len(community_summaries)} communities (without LLM summaries)")
    
    return community_summaries

# -----------------------------
# STEP 7: SAVE GRAPH AND COMMUNITIES
# -----------------------------
def save_knowledge_graph(G, node_communities, community_summaries):
    """Save graph and communities to disk"""
    
    # Save graph as pickle (NetworkX)
    print(f"\n💾 Saving knowledge graph to {GRAPH_OUTPUT_PATH}...")
    graph_data = {
        "graph": G,
        "node_communities": node_communities,
        "community_summaries": community_summaries,
        "metadata": {
            "model_used": LLM_MODEL,
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "num_nodes": G.number_of_nodes(),
            "num_edges": G.number_of_edges(),
            "num_communities": len(set(node_communities.values()))
        }
    }
    
    with open(GRAPH_OUTPUT_PATH, "wb") as f:
        pickle.dump(graph_data, f)
    
    print("✅ Graph saved")
    
    # Save communities as JSON for inspection
    print(f"💾 Saving communities to {COMMUNITIES_OUTPUT_PATH}...")
    
    communities_json = {
        "metadata": graph_data["metadata"],
        "total_communities": len(community_summaries),
        "communities": community_summaries
    }
    
    with open(COMMUNITIES_OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(communities_json, f, indent=2, ensure_ascii=False)
    
    print("✅ Communities saved")

# -----------------------------
# MAIN EXECUTION
# -----------------------------
def main():
    print("=" * 70)
    print(" Knowledge Graph Construction (SemRAG) - Powered by llama3:8b")
    print("=" * 70)
    
    # Verify Ollama is ready
    if not verify_ollama_connection():
        print("\n❌ Please start Ollama and ensure llama3:8b is available")
        return
    
    # Load chunks
    print("\n📂 Loading semantic chunks...")
    chunks = load_chunks(CHUNKS_PATH)
    print(f"✅ Loaded {len(chunks)} chunks")
    
    # Build knowledge graph
    G, entity_metadata = build_knowledge_graph(chunks)
    
    # Detect communities
    node_communities = detect_communities(G)
    
    # Generate community summaries with llama3:8b
    community_summaries = generate_all_community_summaries(G, node_communities, chunks)
    
    # Save everything
    save_knowledge_graph(G, node_communities, community_summaries)
    
    # Print detailed statistics
    print("\n" + "=" * 70)
    print("📊 Knowledge Graph Statistics:")
    print("=" * 70)
    print(f"Total Entities (Nodes):        {G.number_of_nodes()}")
    print(f"Total Relationships (Edges):   {G.number_of_edges()}")
    print(f"Total Communities:             {len(set(node_communities.values()))}")
    print(f"Avg entities per community:    {G.number_of_nodes() / max(len(set(node_communities.values())), 1):.1f}")
    print(f"Graph density:                 {nx.density(G):.4f}")
    
    # Top entities
    top_entities = sorted(G.nodes(data=True), key=lambda x: x[1].get('count', 0), reverse=True)[:5]
    print(f"\nTop 5 Most Mentioned Entities:")
    for entity, data in top_entities:
        print(f"  • {entity.title()}: {data.get('count', 0)} mentions ({data.get('type', 'N/A')})")
    
    print("=" * 70)
    print("✨ Knowledge graph construction completed successfully!")
    print("=" * 70)

if __name__ == "__main__":
    main()