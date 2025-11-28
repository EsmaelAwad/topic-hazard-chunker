# Hybrid Hazard Chunker

**A Probabilistic, Agent-Assisted Strategy for Document Segmentation**

The Hybrid Hazard Chunker is a novel approach to Retrieval-Augmented Generation (RAG) preprocessing. It moves beyond rigid recursive splitting and computationally expensive clustering by treating text segmentation as a signal processing problem.

This system balances two probabilistic forces—semantic distance (content flow) and hazard probability (structural flow)—to mimic human reading behavior. It utilizes a local embedding model for the majority of processing and dynamically engages a Large Language Model (LLM) only when the statistical signals are ambiguous.

## The Intuition

Standard chunking methods often fail to capture the natural flow of a document:
*   **Recursive Splitting:** Breaks text arbitrarily based on character counts, often severing semantic units.
*   **Semantic Clustering:** Requires global context (N x N matrices), making it slow and computationally intensive for large documents.

**The Hybrid Hazard approach models chunking as a Survival Analysis problem.**
It assumes that a paragraph has a "lifespan." As a chunk grows in length, the probability of it ending (the hazard) increases naturally. Simultaneously, semantic shifts in the text exert pressure to break the chunk.

## Architecture

The algorithm processes text as a stream of sentences, maintaining a "Push-Pull" mechanism to determine boundaries.

### 1. The Pull: Semantic Distance
For every new sentence, the system calculates the Cosine Distance between the sentence's embedding and the **running average vector** of the current chunk.
*   **Low Distance:** The sentence is thematically consistent with the current chunk.
*   **High Distance:** The sentence introduces a new topic.

### 2. The Push: Hazard Function
We model the ideal chunk length using a Cumulative Distribution Function (CDF) based on a Normal Distribution.
*   **Low Pressure:** The chunk is short; the algorithm resists splitting even if there is slight semantic drift.
*   **High Pressure:** The chunk is approaching the target length; the algorithm becomes more sensitive to semantic shifts to find a natural break point.

### 3. The Decision Matrix
A weighted score is calculated for every transition:
$$ Score = (w_{sem} \times \text{SemanticDistance}) + (w_{haz} \times \text{HazardProbability}) $$

Based on this score, the system makes one of three decisions:
1.  **Merge ($Score < 0.45$):** The topic is consistent, and the chunk is within size limits.
2.  **Hard Split ($Score > 0.70$):** A clear semantic break occurred, or the chunk exceeded the structural limit.
3.  **Ambiguous ($0.45 \le Score \le 0.70$):** The statistical signal is unclear. The semantic topic shifted slightly, but the chunk is not yet full.

### 4. Agentic Verification
In the **Ambiguous** state, the system freezes and delegates the decision to an LLM. It provides the model with the current context and the target sentence, asking for a binary classification: *"Does this sentence represent a distinct topic shift?"*

This hybrid approach allows for the accuracy of LLM-based chunking at a fraction of the cost and latency, as the LLM is only called for edge cases (typically <20% of transitions).

## Installation

```bash
pip install numpy scipy sentence-transformers google-generativeai
```

## Usage

The system is designed to be model-agnostic. While the example below uses `sentence-transformers` and `google-generativeai` (Gemini), the logic can be adapted for OpenAI, Anthropic, or Hugging Face models.

```python
from chunking_strategy import HybridHazardChunker

# Initialize the chunker
# expected_chunk_len: The soft target for chunk size (in characters)
# std_dev: The structural flexibility (lower = stricter length adherence)
chunker = HybridHazardChunker(
    expected_chunk_len=300, 
    std_dev=100
)

# Process a document
raw_text = "Coffee preparation is the process of turning coffee beans into a beverage..."
chunks = chunker.chunk(raw_text)

# Output results
for i, chunk in enumerate(chunks):
    print(f"Chunk {i+1}: {chunk}")
```

## Configuration

The behavior of the chunker can be tuned via the class initialization parameters:

*   `expected_chunk_len` (int): The center of the Gaussian distribution for chunk length.
*   `std_dev` (int): The standard deviation. A higher value allows for more variation in chunk sizes based on semantic signals.
*   `semantic_weight` (float, default 0.65): Importance of vector similarity.
*   `hazard_weight` (float, default 0.35): Importance of length constraints.

## Requirements

*   Python 3.8+
*   `numpy`
*   `scipy`
*   `sentence-transformers` (for local embeddings)
*   `google-generativeai` (or any other LLM SDK)