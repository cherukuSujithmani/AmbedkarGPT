import re
import json
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import tiktoken
import numpy as np

# -----------------------------
# CONFIG
# -----------------------------
PDF_PATH = r"C:\Users\Sujith Mani\OneDrive\Desktop\AmbedkarGPT\data\Ambedkar_book.pdf"
OUTPUT_PATH = r"C:\Users\Sujith Mani\OneDrive\Desktop\AmbedkarGPT\data\processed\chunks.json"

# Paper parameters (Algorithm 1)
COSINE_DISTANCE_THRESHOLD = 0.15  # θ in paper (using distance, not similarity)
BUFFER_SIZE = 5  # b in paper
MAX_TOKENS = 1024  # T_max in paper
OVERLAP_TOKENS = 128  # Overlap for sub-chunks

# -----------------------------
# MODELS
# -----------------------------
embedding_model = SentenceTransformer("all-MiniLM-L6-v2")
tokenizer = tiktoken.get_encoding("cl100k_base")

# -----------------------------
# STEP 1: LOAD PDF (Line 1 in Algorithm 1)
# -----------------------------
def load_pdf_text(pdf_path):
    """Load and extract text from PDF"""
    reader = PdfReader(pdf_path)
    text = ""
    for page in reader.pages:
        if page.extract_text():
            text += page.extract_text() + "\n"
    return text

# -----------------------------
# STEP 2: SENTENCE SPLITTING (Line 2 in Algorithm 1)
# -----------------------------
def split_sentences(text):
    """Split text into sentences - Line 2: S ← Split(d)"""
    # Better sentence splitting to handle edge cases
    sentences = re.split(r'(?<=[.!?])\s+', text)
    # Filter out empty sentences
    sentences = [s.strip() for s in sentences if s.strip()]
    return sentences

# -----------------------------
# STEP 3: BUFFER MERGE (Line 3 in Algorithm 1)
# -----------------------------
def buffer_merge(sentences, buffer_size):
    """
    Line 3: Ŝ ← BufferMerge(S, b)
    Merge sentences with context from neighbors
    """
    buffered = []
    for i in range(len(sentences)):
        start = max(0, i - buffer_size)
        end = min(len(sentences), i + buffer_size + 1)
        # Combine sentences with buffer context
        buffered.append(" ".join(sentences[start:end]))
    return buffered

# -----------------------------
# STEP 4: COMPUTE EMBEDDINGS (Line 4 in Algorithm 1)
# -----------------------------
def compute_embeddings(buffered_sentences):
    """Line 4: Z ← {z_i = Embed(ŝ_i)}"""
    return embedding_model.encode(buffered_sentences, show_progress_bar=True)

# -----------------------------
# STEP 5: COMPUTE COSINE DISTANCES (Lines 5-6 in Algorithm 1)
# -----------------------------
def compute_cosine_distances(embeddings):
    """
    Lines 5-6: for i = 1 to |Ŝ| - 1 do
                   d_i ← 1 - cos(z_i, z_{i+1})
    """
    distances = []
    for i in range(len(embeddings) - 1):
        # Cosine distance = 1 - cosine similarity
        sim = cosine_similarity([embeddings[i]], [embeddings[i + 1]])[0][0]
        distance = 1 - sim
        distances.append(distance)
    return distances

# -----------------------------
# STEP 6: GROUP INTO CHUNKS (Lines 7-12 in Algorithm 1)
# -----------------------------
def group_sentences_into_chunks(sentences, distances, threshold):
    """
    Lines 8-12: Group sentences based on distance threshold
    if d_i < θ then append to current chunk
    else start new chunk
    """
    chunks = []
    current_chunk = [sentences[0]]
    
    for i in range(len(distances)):
        if distances[i] < threshold:
            # Similar enough - add to current chunk
            current_chunk.append(sentences[i + 1])
        else:
            # Not similar - start new chunk
            chunks.append(" ".join(current_chunk))
            current_chunk = [sentences[i + 1]]
    
    # Add the last chunk
    if current_chunk:
        chunks.append(" ".join(current_chunk))
    
    return chunks

# -----------------------------
# STEP 7: ENFORCE TOKEN LIMITS (Lines 13-15 in Algorithm 1)
# -----------------------------
def count_tokens(text):
    """Count tokens in text"""
    return len(tokenizer.encode(text))

def split_chunk_with_overlap(chunk, max_tokens, overlap_tokens):
    """
    Lines 13-15: if Tokens(c) > T_max then c ← SplitWithOverlap(c)
    Split large chunks into overlapping sub-chunks
    """
    tokens = tokenizer.encode(chunk)
    
    if len(tokens) <= max_tokens:
        return [chunk]
    
    sub_chunks = []
    start = 0
    
    while start < len(tokens):
        # Take max_tokens from start position
        end = min(start + max_tokens, len(tokens))
        sub_tokens = tokens[start:end]
        sub_chunk = tokenizer.decode(sub_tokens)
        sub_chunks.append(sub_chunk)
        
        # Move forward by (max_tokens - overlap_tokens)
        # This creates overlap_tokens overlap between chunks
        if end < len(tokens):
            start = end - overlap_tokens
        else:
            break
    
    return sub_chunks

def enforce_token_limits(chunks, max_tokens, overlap_tokens):
    """
    Lines 13-15: foreach c ∈ C_d do
                     if Tokens(c) > T_max then
                         c ← SplitWithOverlap(c)
    """
    final_chunks = []
    
    for chunk in chunks:
        token_count = count_tokens(chunk)
        
        if token_count > max_tokens:
            # Split into overlapping sub-chunks
            sub_chunks = split_chunk_with_overlap(chunk, max_tokens, overlap_tokens)
            final_chunks.extend(sub_chunks)
        else:
            final_chunks.append(chunk)
    
    return final_chunks

# -----------------------------
# MAIN SEMANTIC CHUNKING (Algorithm 1)
# -----------------------------
def semantic_chunking(text, threshold, buffer_size, max_tokens, overlap_tokens):
    """
    Implementation of Algorithm 1: Semantic Chunking via LLM Embedding and Cosine Similarity
    """
    print("📝 Step 1: Splitting into sentences...")
    sentences = split_sentences(text)
    print(f"   Found {len(sentences)} sentences")
    
    print("🔗 Step 2: Buffer merging...")
    buffered_sentences = buffer_merge(sentences, buffer_size)
    print(f"   Created {len(buffered_sentences)} buffered sentences")
    
    print("🧮 Step 3: Computing embeddings...")
    embeddings = compute_embeddings(buffered_sentences)
    print(f"   Generated embeddings of shape {embeddings.shape}")
    
    print("📊 Step 4: Computing cosine distances...")
    distances = compute_cosine_distances(embeddings)
    print(f"   Computed {len(distances)} distances")
    print(f"   Distance range: [{min(distances):.3f}, {max(distances):.3f}]")
    
    print("🔪 Step 5: Grouping sentences into chunks...")
    chunks = group_sentences_into_chunks(sentences, distances, threshold)
    print(f"   Created {len(chunks)} initial chunks")
    
    print("✂️ Step 6: Enforcing token limits...")
    final_chunks = enforce_token_limits(chunks, max_tokens, overlap_tokens)
    print(f"   Final chunk count: {len(final_chunks)}")
    
    # Print statistics
    token_counts = [count_tokens(c) for c in final_chunks]
    print(f"\n📈 Chunk Statistics:")
    print(f"   Average tokens: {np.mean(token_counts):.1f}")
    print(f"   Min tokens: {min(token_counts)}")
    print(f"   Max tokens: {max(token_counts)}")
    
    return final_chunks

# -----------------------------
# SAVE CHUNKS
# -----------------------------
def save_chunks(chunks, output_path):
    """Save chunks to JSON file"""
    # Create structured output with metadata
    output = {
        "metadata": {
            "total_chunks": len(chunks),
            "threshold": COSINE_DISTANCE_THRESHOLD,
            "buffer_size": BUFFER_SIZE,
            "max_tokens": MAX_TOKENS,
            "overlap_tokens": OVERLAP_TOKENS
        },
        "chunks": [
            {
                "id": i,
                "text": chunk,
                "token_count": count_tokens(chunk)
            }
            for i, chunk in enumerate(chunks)
        ]
    }
    
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)

# -----------------------------
# MAIN EXECUTION
# -----------------------------
if __name__ == "__main__":
    print("=" * 60)
    print("SemRAG Semantic Chunking (Algorithm 1)")
    print("=" * 60)
    
    print("\n📘 Loading PDF...")
    text = load_pdf_text(PDF_PATH)
    print(f"   Loaded {len(text)} characters")
    
    print("\n🧠 Performing semantic chunking...")
    chunks = semantic_chunking(
        text,
        threshold=COSINE_DISTANCE_THRESHOLD,
        buffer_size=BUFFER_SIZE,
        max_tokens=MAX_TOKENS,
        overlap_tokens=OVERLAP_TOKENS
    )
    
    print(f"\n✅ Total semantic chunks created: {len(chunks)}")
    
    print("\n💾 Saving chunks...")
    save_chunks(chunks, OUTPUT_PATH)
    print(f"   Chunks saved to: {OUTPUT_PATH}")
    
    print("\n" + "=" * 60)
    print("✨ Semantic chunking completed successfully!")
    print("=" * 60)