import os
from pathlib import Path
from langchain_openai import ChatOpenAI
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.messages import SystemMessage, HumanMessage, convert_to_messages
from langchain_core.documents import Document
from langchain_community.retrievers import BM25Retriever

from dotenv import load_dotenv
from sentence_transformers import CrossEncoder

load_dotenv(override=True)

# ── Retrieval hyperparameters ────────────────────────────────────────────────
RETRIEVAL_K   = 7     # context slots passed to the LLM (each ≈5 k chars after SmallToBig)
CANDIDATE_K   = 30    # candidates per retriever per query before re-ranking
RRF_K         = 60    # RRF constant; standard value
MULTI_QUERY_N = 4     # sub-queries; broader coverage aids holistic/spanning questions
WINDOW        = 2     # SmallToBig window radius (±WINDOW neighbouring chunks merged)
CROSS_ENCODER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

# ── Model settings ───────────────────────────────────────────────────────────
# Dual-model architecture: cheap fast model for query expansion,
# powerful reasoning model for answer generation.
QUERY_MODEL  = "openai/gpt-4.1-nano"      # fast, cheap sub-query expansion
ANSWER_MODEL = "deepseek/deepseek-r1"     # reasoning model for thorough answers

DB_NAME = str(Path(__file__).parent.parent / "vector_db")

embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

SYSTEM_PROMPT = """
You are a knowledgeable, friendly assistant representing the company Insurellm.
Use ALL relevant information from the provided context to give a complete, thorough answer.
For multi-part or holistic questions, enumerate every relevant item you find in the context
(products, employees, contract terms, etc.) — do not stop after the first few.
Address every part of multi-part questions explicitly and systematically.
If the context contains partial information, share everything you know and note any gaps.
If you don't know the answer, say so.

Context:
{context}
"""

QUERY_EXPANSION_PROMPT = """Given the following question, generate {n} diverse search queries.
Each query should target a different aspect, entity, or sub-topic needed for a complete answer.
Make queries specific and varied — avoid rephrasing the same question.
Output only the queries, one per line, no numbering, no extra text.

Question: {question}
Queries:"""

vectorstore = Chroma(persist_directory=DB_NAME, embedding_function=embeddings)

# Load all stored documents; split leaf chunks from RAPTOR summary nodes
_stored = vectorstore._collection.get(include=["documents", "metadatas"])
_all_docs = [
    Document(page_content=text, metadata=meta)
    for text, meta in zip(_stored["documents"], _stored["metadatas"])
]

# Leaf-only docs for BM25 (RAPTOR summary nodes never enter the leaf retrieval pool)
_leaf_docs = [d for d in _all_docs if d.metadata.get("level", 0) == 0]

# Fast neighbour lookup for SmallToBig expansion
_chunk_map: dict[tuple[str, int], str] = {
    (doc.metadata.get("source", ""), doc.metadata.get("chunk_index", 0)): doc.page_content
    for doc in _leaf_docs
}

bm25_retriever = BM25Retriever.from_documents(_leaf_docs, k=CANDIDATE_K)
dense_retriever = vectorstore.as_retriever(search_kwargs={"k": CANDIDATE_K})

# gpt-4.1-nano: fast & cheap — used only for generating sub-queries
query_llm = ChatOpenAI(
    temperature=0,
    model=QUERY_MODEL,
    base_url="https://openrouter.ai/api/v1",
    api_key=os.environ["OPENROUTER_API_KEY"],
)

# DeepSeek-R1: reasoning model — used for final answer generation.
# temperature=0.6 is the value recommended by DeepSeek for R1 reasoning tasks.
answer_llm = ChatOpenAI(
    temperature=0.6,
    model=ANSWER_MODEL,
    base_url="https://openrouter.ai/api/v1",
    api_key=os.environ["OPENROUTER_API_KEY"],
)

cross_encoder = CrossEncoder(CROSS_ENCODER_MODEL)


def _expand_chunk(doc: Document) -> Document:
    """
    Small-to-Big context expansion: replace a chunk's text with a merged window
    of its ±WINDOW surrounding chunks from the same source document.
    Retrieval uses the small chunk (precision); the LLM sees the wider window (recall).
    """
    src = doc.metadata.get("source", "")
    idx = doc.metadata.get("chunk_index", 0)
    parts = [
        _chunk_map[(src, idx + offset)]
        for offset in range(-WINDOW, WINDOW + 1)
        if (src, idx + offset) in _chunk_map
    ]
    return Document(page_content="\n".join(parts) if parts else doc.page_content,
                    metadata=doc.metadata)


def _rrf_hybrid_retrieve(query: str) -> list[Document]:
    """
    Reciprocal Rank Fusion (RRF) hybrid retrieval.

    BM25 (keyword) and dense (semantic) each return CANDIDATE_K candidates
    independently.  Each document's combined RRF score is:

        score(d) = 1/(RRF_K + rank_bm25) + 1/(RRF_K + rank_dense)

    Documents appearing highly in both lists rise to the top; documents unique
    to one list are retained but ranked lower.  Only leaf-level chunks returned.
    """
    bm25_docs = bm25_retriever.invoke(query)
    dense_raw  = dense_retriever.invoke(query)
    dense_docs = [d for d in dense_raw if d.metadata.get("level", 0) == 0]

    rrf_scores: dict[str, float] = {}
    doc_map:    dict[str, Document] = {}

    for rank, doc in enumerate(bm25_docs):
        key = doc.page_content[:200]
        rrf_scores[key] = rrf_scores.get(key, 0.0) + 1.0 / (RRF_K + rank)
        doc_map[key] = doc

    for rank, doc in enumerate(dense_docs):
        key = doc.page_content[:200]
        rrf_scores[key] = rrf_scores.get(key, 0.0) + 1.0 / (RRF_K + rank)
        doc_map[key] = doc

    ranked = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)
    return [doc_map[key] for key, _ in ranked]


def _expand_queries(question: str) -> list[str]:
    """Generate MULTI_QUERY_N diverse sub-queries with the fast query_llm."""
    prompt = QUERY_EXPANSION_PROMPT.format(n=MULTI_QUERY_N, question=question)
    response = query_llm.invoke([HumanMessage(content=prompt)])
    queries = [q.strip() for q in response.content.strip().split("\n") if q.strip()]
    return [question] + queries[:MULTI_QUERY_N]


def fetch_context(question: str) -> list[Document]:
    """
    Four-stage retrieval pipeline:

    1. Multi-query expansion (query_llm): generate MULTI_QUERY_N sub-queries.
    2. RRF hybrid retrieval per sub-query: BM25 + dense → RRF fusion (leaf docs only).
    3. Cross-encoder re-ranking on the unified candidate pool → top-RETRIEVAL_K.
    4. SmallToBig expansion: each selected chunk → ±WINDOW neighbours merged.
    """
    queries = _expand_queries(question)

    seen, all_candidates = set(), []
    for q in queries:
        for doc in _rrf_hybrid_retrieve(q):
            key = doc.page_content[:200]
            if key not in seen:
                seen.add(key)
                all_candidates.append(doc)

    pairs  = [[question, doc.page_content] for doc in all_candidates]
    scores = cross_encoder.predict(pairs)
    ranked = sorted(zip(scores, all_candidates), key=lambda x: x[0], reverse=True)
    top_k  = [doc for _, doc in ranked[:RETRIEVAL_K]]

    return [_expand_chunk(doc) for doc in top_k]


def answer_question(question: str, history: list[dict] = []) -> tuple[str, list[Document]]:
    """Answer the given question with RAG; return the answer and retrieved context."""
    docs    = fetch_context(question)
    context = "\n\n".join(doc.page_content for doc in docs)
    system_prompt = SYSTEM_PROMPT.format(context=context)
    messages = [SystemMessage(content=system_prompt)]
    messages.extend(convert_to_messages(history))
    messages.append(HumanMessage(content=question))
    response = answer_llm.invoke(messages)
    return response.content, docs
