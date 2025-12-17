import json
import pickle
from typing import List, Dict, Optional
import sys
import os

# Add parent directory to path for imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

try:
    import ollama
    OLLAMA_AVAILABLE = True
except ImportError:
    OLLAMA_AVAILABLE = False
    print("⚠️ Ollama not installed. Run: pip install ollama")

# Import retrieval functions
from retrieval.retrieval_system import hybrid_search, local_graph_rag_search, global_graph_rag_search

# -----------------------------
# CONFIG
# -----------------------------
LLM_MODEL = "llama3:8b"
LLM_TEMPERATURE = 0.7
LLM_MAX_TOKENS = 200  # Reduced from 500 for faster generation
ENABLE_STREAMING = True  # Enable streaming for real-time feedback

# -----------------------------
# PROMPT TEMPLATES
# -----------------------------
class PromptTemplates:
    """Prompt templates for different query types"""
    
    @staticmethod
    def get_base_prompt(query: str, context: str, entities: Optional[List[str]] = None) -> str:
        """
        Base prompt template - OPTIMIZED FOR SPEED
        """
        # Shorter, more focused prompt
        prompt = f"""Based on Dr. B.R. Ambedkar's writings below, answer this question concisely:

CONTEXT: {context[:1500]}

QUESTION: {query}

Give a clear, 2-3 sentence answer:"""
        return prompt
    
    @staticmethod
    def get_summary_prompt(query: str, local_context: str, global_context: str) -> str:
        """
        Prompt for combining local and global context
        """
        prompt = f"""You are an AI assistant specialized in Dr. B.R. Ambedkar's works.

Answer the following question using both specific details and broader thematic context from Ambedkar's writings.

SPECIFIC CONTEXT (from related entities):
{local_context}

THEMATIC CONTEXT (from broader topics):
{global_context}

QUESTION: {query}

Provide a comprehensive answer that synthesizes both the specific details and broader themes. Be accurate and well-structured.

ANSWER:"""
        return prompt
    
    @staticmethod
    def get_citation_prompt(query: str, context: str, chunk_ids: List[int]) -> str:
        """
        Prompt that encourages citations
        """
        sources = ", ".join([f"Chunk {cid}" for cid in chunk_ids])
        
        prompt = f"""You are an AI assistant specialized in Dr. B.R. Ambedkar's works.

Based on the context below (Sources: {sources}), answer the question and mention which aspects come from the provided sources.

CONTEXT:
{context}

QUESTION: {query}

Provide a clear answer and naturally reference the sources when making specific claims (e.g., "According to the text..." or "Ambedkar discusses...").

ANSWER:"""
        return prompt

# -----------------------------
# ANSWER GENERATOR
# -----------------------------
class AnswerGenerator:
    """
    Generate answers using LLM with retrieved context
    """
    
    def __init__(self, model: str = LLM_MODEL):
        self.model = model
        self.prompt_templates = PromptTemplates()
        
        if not OLLAMA_AVAILABLE:
            raise ImportError("Ollama not available")
    
    def generate_answer(
        self,
        query: str,
        retrieved_results: List[Dict],
        search_type: str = "hybrid",
        temperature: float = LLM_TEMPERATURE,
        max_tokens: int = LLM_MAX_TOKENS
    ) -> Dict:
        """
        Generate answer from retrieved context
        
        Args:
            query: User question
            retrieved_results: Results from retrieval system
            search_type: Type of search used
            temperature: LLM temperature
            max_tokens: Max tokens for response
            
        Returns:
            Dictionary with answer and metadata
        """
        
        if not retrieved_results:
            return {
                "answer": "I couldn't find relevant information in Dr. Ambedkar's works to answer this question. Please try rephrasing or ask about topics like caste system, untouchability, constitution, Buddhism, or social reform.",
                "sources": [],
                "context_used": ""
            }
        
        # Prepare context from retrieved chunks (LIMIT TO TOP 3 FOR SPEED)
        context_parts = []
        chunk_ids = []
        entities = []
        
        for idx, result in enumerate(retrieved_results[:3], 1):  # Reduced from 5 to 3
            chunk_ids.append(result["chunk_id"])
            # Limit each chunk to 500 chars for speed
            chunk_text = result['text'][:500] + "..." if len(result['text']) > 500 else result['text']
            context_parts.append(f"[{idx}] {chunk_text}\n")
            
            # Collect entities if available
            if "entities" in result:
                for entity in result["entities"][:3]:  # Limit entities
                    if entity["name"] not in entities:
                        entities.append(entity["name"])
        
        context = "\n".join(context_parts)
        
        # Choose appropriate prompt
        if search_type == "hybrid" and len(retrieved_results) > 0:
            # Check if we have both local and global results
            has_local = any(r.get("source") == "local" for r in retrieved_results)
            has_global = any(r.get("source") == "global" for r in retrieved_results)
            
            if has_local and has_global:
                local_context = "\n".join([
                    r["text"] for r in retrieved_results if r.get("source") == "local"
                ])
                global_context = "\n".join([
                    r["text"] for r in retrieved_results if r.get("source") == "global"
                ])
                prompt = self.prompt_templates.get_summary_prompt(
                    query, local_context, global_context
                )
            else:
                prompt = self.prompt_templates.get_base_prompt(
                    query, context, entities if entities else None
                )
        else:
            prompt = self.prompt_templates.get_citation_prompt(
                query, context, chunk_ids
            )
        
        # Generate answer with LLM - OPTIMIZED
        try:
            print(f"⚡ Generating answer (max {max_tokens} tokens)...")
            
            response = ollama.generate(
                model=self.model,
                prompt=prompt,
                options={
                    'temperature': temperature,
                    'num_predict': max_tokens,  # Keep it low (200)
                    'top_p': 0.9,
                    'top_k': 40,
                    'num_ctx': 2048  # Reduce context window for speed
                }
            )
            
            answer = response['response'].strip()
            
            return {
                "answer": answer,
                "sources": [
                    {
                        "chunk_id": result["chunk_id"],
                        "similarity": result["similarity"],
                        "text": result["text"][:200] + "..." if len(result["text"]) > 200 else result["text"],
                        "source_type": result.get("source", "unknown")
                    }
                    for result in retrieved_results[:5]
                ],
                "context_used": context,
                "entities": entities,
                "search_type": search_type
            }
            
        except Exception as e:
            return {
                "answer": f"Error generating answer: {str(e)}",
                "sources": [],
                "context_used": context,
                "error": str(e)
            }
    
    def generate_with_local_search(self, query: str, history: Optional[str] = None) -> Dict:
        """Generate answer using local search"""
        results = local_graph_rag_search(query, history)
        return self.generate_answer(query, results, search_type="local")
    
    def generate_with_global_search(self, query: str) -> Dict:
        """Generate answer using global search"""
        results = global_graph_rag_search(query)
        return self.generate_answer(query, results, search_type="global")
    
    def generate_with_hybrid_search(self, query: str, history: Optional[str] = None) -> Dict:
        """Generate answer using hybrid search (recommended)"""
        search_results = hybrid_search(query, history)
        return self.generate_answer(
            query,
            search_results["combined_results"],
            search_type="hybrid"
        )

# -----------------------------
# DEMO
# -----------------------------
def demo():
    """Demo the answer generator"""
    print("=" * 70)
    print(" Answer Generator Demo")
    print("=" * 70)
    
    generator = AnswerGenerator()
    
    sample_queries = [
        "What did Ambedkar say about untouchability?",
        "What was Ambedkar's role in the Indian Constitution?",
        "What were Ambedkar's views on Buddhism?"
    ]
    
    for query in sample_queries:
        print(f"\n{'=' * 70}")
        print(f"Question: {query}")
        print('=' * 70)
        
        result = generator.generate_with_hybrid_search(query)
        
        print(f"\n📝 Answer:")
        print(result["answer"])
        
        print(f"\n📚 Sources used: {len(result['sources'])}")
        for idx, source in enumerate(result["sources"], 1):
            print(f"   [{idx}] Chunk {source['chunk_id']} (similarity: {source['similarity']:.3f})")
        
        print()

if __name__ == "__main__":
    demo()