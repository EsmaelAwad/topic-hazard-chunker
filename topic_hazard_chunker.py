import numpy as np
from scipy.stats import norm
from sentence_transformers import SentenceTransformer
import google.generativeai as genai
import re
import json
import time

# ==========================================
# ⚙️ CONFIGURATION
# ==========================================
# Get your free key: https://aistudio.google.com/
GOOGLE_API_KEY = "YOUR_API_KEY_HERE" 
genai.configure(api_key=GOOGLE_API_KEY)

# We use Gemini 2.0 Flash because it's fast and currently free.
# You can swap this for GPT-4o-mini or a local Llama model.
MODEL_NAME = 'gemini-2.0-flash'

class HybridHazardChunker:
    """
    A RAG Chunker that mimics human reading behavior.
    
    It balances two probabilistic forces:
    1. Semantic Distance (The "Pull"): "Did the topic change?"
    2. Hazard Probability (The "Push"): "Is this paragraph getting too long?"
    
    It uses a fast local embedding model for 80% of decisions and only 
    calls an LLM for the confusing 20% (Ambiguous cases).
    """

    def __init__(self, expected_chunk_len=300, std_dev=100):
        print("\n[System] Loading local embedding model (CPU)...")
        # Lightweight, fast, runs locally. 
        self.encoder = SentenceTransformer('all-MiniLM-L6-v2') 
        
        # Hazard Function Parameters (The "Structure")
        self.expected_len = expected_chunk_len
        self.std_dev = std_dev
        
        print(f"[System] Initializing Agentic Verifier: {MODEL_NAME}...")
        self.llm = genai.GenerativeModel(MODEL_NAME)

    def _get_hazard_prob(self, current_len):
        """
        Calculates the 'Hazard Probability' using a Cumulative Distribution Function (CDF).
        
        Intuition:
        - At 50 chars: Probability of splitting is near 0%.
        - At 300 chars: Probability is 50%.
        - At 500 chars: Probability is near 100% (The 'Pressure' to split is high).
        """
        return norm.cdf(current_len, loc=self.expected_len, scale=self.std_dev)

    def _clean_json_response(self, text):
        """Helper to sanitize LLM output."""
        clean_text = re.sub(r'```json\s*', '', text)
        clean_text = re.sub(r'```\s*', '', clean_text)
        return clean_text.strip()

    def _ask_llm_is_split(self, context, target, next_sent):
        """
        The Agentic Step. 
        Only called when the Math is unsure (Score between 0.45 and 0.70).
        """
        prompt = f"""
        You are a text segmentation expert.
        Analyze the semantic flow.
        
        [CONTEXT END]: "...{context[-300:]}"
        [TARGET SENTENCE]: "{target}"
        [NEXT SENTENCE]: "{next_sent}"
        
        Does the [TARGET SENTENCE] represent a distinct topic shift that requires a new paragraph/chunk?
        Respond ONLY with valid JSON: {{"is_split": true/false, "reason": "short explanation"}}
        """
        try:
            print("   📡 AMBIGUITY DETECTED -> Querying LLM for verification...")
            time.sleep(1) # Safety sleep for rate limits
            response = self.llm.generate_content(prompt)
            cleaned_text = self._clean_json_response(response.text)
            return json.loads(cleaned_text)
        except Exception as e:
            print(f"   [LLM ERROR]: {e}")
            return {"is_split": False, "reason": "LLM Failure"}

    def chunk(self, text):
        """
        The Main Loop.
        """
        # 1. Atomic Split (Sentence Level)
        sentences = [s.strip() + "." for s in text.split(".") if s.strip()]
        
        # 2. Bulk Embedding (Fast Vectorization)
        embeddings = self.encoder.encode(sentences)
        
        chunks = []
        current_chunk_sents = [sentences[0]]
        current_chunk_len = len(sentences[0])
        current_topic_vec = embeddings[0]
        
        print(f"\n{'='*60}")
        print(f"STARTING STREAM: {len(sentences)} sentences")
        print(f"{'='*60}")
        print(f"Initial Buffer: '{sentences[0][:50]}...'")
        
        for i in range(1, len(sentences)):
            target_sent = sentences[i]
            target_vec = embeddings[i]
            
            # --- THE MATH ---
            # 1. Semantic Distance (0.0 to 1.0)
            # High Distance = High Surprise = Likely Split
            sim = np.dot(current_topic_vec, target_vec) / (np.linalg.norm(current_topic_vec) * np.linalg.norm(target_vec))
            semantic_dist = 1 - sim
            
            # 2. Hazard Probability (0.0 to 1.0)
            # High Hazard = Chunk is full = Likely Split
            hazard_prob = self._get_hazard_prob(current_chunk_len)
            
            # 3. The Fusion Score
            # We trust semantics more (65%), but structural pressure (35%) grows over time.
            split_score = (semantic_dist * 0.65) + (hazard_prob * 0.35)
            
            print(f"\n--- Step {i}: Analyzing Sentence ---")
            print(f"   Input: '{target_sent[:50]}...'")
            print(f"   Stats: Dist={semantic_dist:.2f} | Haz={hazard_prob:.2f} | Score={split_score:.2f}")
            
            # --- THE DECISION ---
            is_split = False
            decision_source = "Math"
            reason = ""
            
            if split_score > 0.70:
                is_split = True
                decision_source = "HARD SPLIT (Math)"
                reason = "Score > 0.70 (Semantic Shift + High Pressure)"
            elif split_score < 0.45:
                is_split = False
                decision_source = "MERGE (Math)"
                reason = "Score < 0.45 (Topic Consistent)"
            else:
                # The "Ambiguous Zone"
                context_str = " ".join(current_chunk_sents)
                next_s = sentences[i+1] if i+1 < len(sentences) else ""
                
                llm_resp = self._ask_llm_is_split(context_str, target_sent, next_s)
                is_split = llm_resp.get("is_split", False)
                decision_source = "LLM AGENT"
                reason = llm_resp.get("reason", "Unknown")

            # --- EXECUTION ---
            if is_split:
                finalized_text = " ".join(current_chunk_sents)
                chunks.append(finalized_text)
                
                print(f"   👉 ACTION: [{decision_source}] -> SPLIT! ✂️")
                if decision_source == "LLM AGENT":
                    print(f"      Reason: {reason}")
                print(f"      🎉 COMPLETED CHUNK {len(chunks)}: \"{finalized_text[:60]}...\"")
                
                # Reset Buffer
                current_chunk_sents = [target_sent]
                current_chunk_len = len(target_sent)
                current_topic_vec = target_vec # New topic center
                print(f"      🆕 New Buffer Started: \"{target_sent[:40]}...\"")
                
            else:
                current_chunk_sents.append(target_sent)
                current_chunk_len += len(target_sent)
                # Moving Average: Slowly evolve the topic vector as the chunk grows
                current_topic_vec = (current_topic_vec + target_vec) / 2
                
                print(f"   👉 ACTION: [{decision_source}] -> MERGE 🔗")
                if decision_source == "LLM AGENT":
                    print(f"      Reason: {reason}")
                print(f"      buffer growing... now {current_chunk_len} chars.")

        # Final Cleanup
        if current_chunk_sents:
            chunks.append(" ".join(current_chunk_sents))
            print(f"\nEnd of text. Saving final buffer as Chunk {len(chunks)}.")
            
        return chunks

# ==========================================
# TEST RUN
# ==========================================
if __name__ == "__main__":
    text = """
    Coffee preparation is the process of turning coffee beans into a beverage. The specific steps vary with the type of coffee and with the raw materials. The process includes four basic steps: raw coffee beans must be roasted, the roasted coffee beans must be ground, the ground coffee must be mixed with hot water, and finally the liquid coffee must be separated from the used grounds. Roasting is essential to develop the flavor. Green beans are heated to between 370 and 540 °F. Speaking of heat, let's talk about the French Press method. The French Press requires a coarser grind than a drip coffee maker. You add water just off the boil and let it steep for four minutes. Plunging the filter separates the grounds. However, espresso is totally different. It requires high pressure and very fine grounds. The machine forces water through a 'puck' of coffee. This creates crema, a flavorful foam.
    """

    chunker = HybridHazardChunker(expected_chunk_len=200, std_dev=50)
    final_chunks = chunker.chunk(text)

    print("\n" + "="*50)
    print(f"FINAL RESULT: {len(final_chunks)} Intelligent Chunks")
    print("="*50)
    for i, c in enumerate(final_chunks):
        print(f"[{i+1}] {c}\n")