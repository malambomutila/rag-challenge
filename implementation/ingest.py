import os
import glob
from collections import defaultdict
from pathlib import Path

from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.documents import Document
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage
from dotenv import load_dotenv

MODEL = "openai/gpt-4.1-nano"

DB_NAME = str(Path(__file__).parent.parent / "vector_db")
KNOWLEDGE_BASE = str(Path(__file__).parent.parent / "knowledge-base")

embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

load_dotenv(override=True)


def fetch_documents():
    folders = glob.glob(str(Path(KNOWLEDGE_BASE) / "*"))
    documents = []
    for folder in folders:
        doc_type = os.path.basename(folder)
        loader = DirectoryLoader(
            folder, glob="**/*.md", loader_cls=TextLoader, loader_kwargs={"encoding": "utf-8"}
        )
        folder_docs = loader.load()
        for doc in folder_docs:
            doc.metadata["doc_type"] = doc_type
            documents.append(doc)
    return documents


def create_chunks(documents):
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
    chunks = text_splitter.split_documents(documents)
    source_counters: dict[str, int] = {}
    for chunk in chunks:
        src = chunk.metadata.get("source", "")
        idx = source_counters.get(src, 0)
        chunk.metadata["chunk_index"] = idx
        chunk.metadata["level"] = 0  # leaf level
        source_counters[src] = idx + 1
    return chunks


def _llm_summarize(llm: ChatOpenAI, text: str, context_label: str, max_input: int = 8000) -> str:
    """Produce a comprehensive summary of `text` using the LLM."""
    prompt = (
        f"You are summarizing knowledge base content for an insurance company called Insurellm.\n"
        f"Produce a thorough summary of the following {context_label}.\n"
        f"Capture ALL key facts: names, dates, prices, product features, policy limits, roles, "
        f"contract terms, relationships, and any numerical values.\n"
        f"Be exhaustive — this summary will be used to answer detailed questions.\n\n"
        f"Content:\n{text[:max_input]}\n\nSummary:"
    )
    response = llm.invoke([HumanMessage(content=prompt)])
    return response.content.strip()


def _l2_roster_prompt(category: str, combined: str, n_docs: int) -> str:
    """Build a category-specific L2 roster prompt that forces exhaustive enumeration."""
    if category == "employees":
        return (
            f"You are building a complete employee directory for Insurellm.\n"
            f"Below are summaries for ALL {n_docs} employees. "
            f"Create a numbered directory that lists EVERY employee.\n"
            f"For each person include: full name, job title, department, "
            f"key responsibilities, notable skills, and any highlighted projects or achievements.\n"
            f"Do NOT omit any employee — the list must be exhaustive.\n\n"
            f"Employee summaries:\n{combined[:22000]}\n\n"
            f"Complete Insurellm employee directory ({n_docs} employees):"
        )
    elif category == "products":
        return (
            f"You are building a complete product catalog for Insurellm.\n"
            f"Below are summaries for ALL {n_docs} products. "
            f"Create a numbered catalog that covers EVERY product.\n"
            f"For each product include: product name, description, target market, "
            f"key features, pricing tiers, and notable use cases or differentiators.\n"
            f"Do NOT omit any product — the catalog must be exhaustive.\n\n"
            f"Product summaries:\n{combined[:22000]}\n\n"
            f"Complete Insurellm product catalog ({n_docs} products):"
        )
    elif category == "contracts":
        return (
            f"You are building a complete contract registry for Insurellm.\n"
            f"Below are summaries for ALL {n_docs} client contracts. "
            f"Create a numbered registry that covers EVERY contract.\n"
            f"For each contract include: client/partner company name, Insurellm product covered, "
            f"contract start and end dates, key financial terms or values, "
            f"key performance metrics or SLAs, and any special conditions.\n"
            f"Do NOT omit any contract — the registry must be exhaustive.\n\n"
            f"Contract summaries:\n{combined[:22000]}\n\n"
            f"Complete Insurellm contract registry ({n_docs} contracts):"
        )
    else:  # company
        return (
            f"You are building a comprehensive company overview for Insurellm.\n"
            f"Below are summaries of the company-level knowledge base documents.\n"
            f"Write a detailed overview covering: company history and mission, "
            f"all products offered, company culture and values, career opportunities, "
            f"key leadership, and any other notable facts.\n\n"
            f"Company summaries:\n{combined[:22000]}\n\n"
            f"Comprehensive Insurellm company overview:"
        )


def build_raptor_summaries(leaf_chunks: list[Document], llm: ChatOpenAI) -> list[Document]:
    """
    Build RAPTOR hierarchical summary nodes from leaf chunks.

    Level 1 — per source document: collapses all chunks of each file into one
    comprehensive summary. Gives the retriever a single node that answers any
    question about that specific document without relying on chunk boundaries.

    Level 2 — per doc_type category: summarises all L1 nodes within a category
    (company / contracts / employees / products) into one cross-document synthesis.
    This directly targets holistic questions like "list all products" or "who are
    all the employees?" that require spanning many documents.

    Both levels are indexed alongside leaf chunks in the same Chroma collection,
    so the retriever — BM25 + dense + cross-encoder — naturally selects the right
    granularity per query.
    """
    # ── Level 1: one summary per source document ──────────────────────────────
    source_groups: dict[str, list[Document]] = defaultdict(list)
    for chunk in leaf_chunks:
        src = chunk.metadata.get("source", "unknown")
        source_groups[src].append(chunk)

    print(f"  Building L1 RAPTOR summaries for {len(source_groups)} source documents …")
    l1_summaries: list[Document] = []
    for i, (src, chunks) in enumerate(source_groups.items(), 1):
        combined = "\n\n".join(c.page_content for c in chunks)
        doc_type = chunks[0].metadata.get("doc_type", "unknown")
        label = f"document '{Path(src).name}' ({doc_type})"
        summary_text = _llm_summarize(llm, combined, label, max_input=8000)
        l1_summaries.append(
            Document(
                page_content=summary_text,
                metadata={
                    "source": f"raptor_L1::{src}",
                    "original_source": src,
                    "doc_type": doc_type,
                    "level": 1,
                    "chunk_index": 0,
                },
            )
        )
        print(f"    L1 [{i}/{len(source_groups)}] {Path(src).name}", end="\r")

    print()

    # ── Level 2: one exhaustive roster per category ───────────────────────────
    # L2 nodes are structured rosters (not prose summaries) designed to answer
    # "list all X" questions completely: every employee, product, or contract
    # is explicitly enumerated with key details.
    category_groups: dict[str, list[Document]] = defaultdict(list)
    for doc in l1_summaries:
        cat = doc.metadata.get("doc_type", "unknown")
        category_groups[cat].append(doc)

    print(f"  Building L2 RAPTOR rosters for {len(category_groups)} categories …")
    l2_summaries: list[Document] = []
    for cat, docs in category_groups.items():
        combined = "\n\n---\n\n".join(d.page_content for d in docs)
        prompt = _l2_roster_prompt(cat, combined, len(docs))
        response = llm.invoke([HumanMessage(content=prompt)])
        roster_text = response.content.strip()
        l2_summaries.append(
            Document(
                page_content=roster_text,
                metadata={
                    "source": f"raptor_L2::{cat}",
                    "doc_type": cat,
                    "level": 2,
                    "chunk_index": 0,
                },
            )
        )
        print(f"    L2 [{cat}] done ({len(roster_text)} chars)")

    n_l1 = len(l1_summaries)
    n_l2 = len(l2_summaries)
    print(f"  RAPTOR complete: {n_l1} L1 + {n_l2} L2 = {n_l1 + n_l2} summary nodes")
    return l1_summaries + l2_summaries


def create_embeddings(chunks):
    if os.path.exists(DB_NAME):
        Chroma(persist_directory=DB_NAME, embedding_function=embeddings).delete_collection()

    vectorstore = Chroma.from_documents(
        documents=chunks, embedding=embeddings, persist_directory=DB_NAME
    )

    collection = vectorstore._collection
    count = collection.count()
    sample_embedding = collection.get(limit=1, include=["embeddings"])["embeddings"][0]
    dimensions = len(sample_embedding)
    print(f"There are {count:,} vectors with {dimensions:,} dimensions in the vector store")
    return vectorstore


def _load_l1_from_store() -> list[Document]:
    """Load existing RAPTOR L1 nodes from the current vector store."""
    store = Chroma(persist_directory=DB_NAME, embedding_function=embeddings)
    stored = store._collection.get(include=["documents", "metadatas"])
    return [
        Document(page_content=text, metadata=meta)
        for text, meta in zip(stored["documents"], stored["metadatas"])
        if meta.get("level", 0) == 1
    ]


if __name__ == "__main__":
    import sys

    l2_only = "--l2-only" in sys.argv

    llm = ChatOpenAI(
        temperature=0,
        model=MODEL,
        base_url="https://openrouter.ai/api/v1",
        api_key=os.environ["OPENROUTER_API_KEY"],
    )

    if l2_only:
        # Fast path: reload leaf chunks and existing L1 nodes; only regenerate L2
        print("--l2-only mode: reusing existing L1 RAPTOR nodes, regenerating L2 only …")
        documents = fetch_documents()
        leaf_chunks = create_chunks(documents)
        print(f"  {len(leaf_chunks)} leaf chunks recreated")

        l1_nodes = _load_l1_from_store()
        print(f"  {len(l1_nodes)} L1 RAPTOR nodes loaded from store")

        # Build only L2 rosters
        category_groups: dict[str, list[Document]] = defaultdict(list)
        for doc in l1_nodes:
            cat = doc.metadata.get("doc_type", "unknown")
            category_groups[cat].append(doc)

        print(f"  Building L2 RAPTOR rosters for {len(category_groups)} categories …")
        l2_nodes: list[Document] = []
        for cat, docs in category_groups.items():
            combined = "\n\n---\n\n".join(d.page_content for d in docs)
            prompt = _l2_roster_prompt(cat, combined, len(docs))
            response = llm.invoke([HumanMessage(content=prompt)])
            roster_text = response.content.strip()
            l2_nodes.append(
                Document(
                    page_content=roster_text,
                    metadata={
                        "source": f"raptor_L2::{cat}",
                        "doc_type": cat,
                        "level": 2,
                        "chunk_index": 0,
                    },
                )
            )
            print(f"    L2 [{cat}] done ({len(roster_text)} chars)")

        all_chunks = leaf_chunks + l1_nodes + l2_nodes
        print(f"Ingesting {len(all_chunks)} total nodes …")
        create_embeddings(all_chunks)
    else:
        documents = fetch_documents()
        leaf_chunks = create_chunks(documents)
        print(f"Created {len(leaf_chunks)} leaf chunks")

        print("Building RAPTOR summary tree …")
        raptor_nodes = build_raptor_summaries(leaf_chunks, llm)

        all_chunks = leaf_chunks + raptor_nodes
        print(f"Ingesting {len(all_chunks)} total nodes ({len(leaf_chunks)} leaves + {len(raptor_nodes)} RAPTOR) …")
        create_embeddings(all_chunks)

    print("Ingestion complete")
