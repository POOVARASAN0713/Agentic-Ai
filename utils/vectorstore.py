"""
ChromaDB Vector Database Management Module.
Manages persistent vector collections for FAQs and Policy Documents
using multilingual embeddings and similarity search routines.
"""

from pathlib import Path
from typing import List, Dict, Any, Tuple, Optional
import chromadb
from chromadb.config import Settings

from utils.config import config
from utils.embeddings import embedding_manager
from utils.logging_utils import get_logger
import re
from collections import OrderedDict
from copy import deepcopy
try:
    from rank_bm25 import BM25Okapi
except ImportError:  # Keep retrieval available in restricted/offline deployments.
    BM25Okapi = None

logger = get_logger("VectorStore")


class VectorStoreManager:
    """
    Manages ChromaDB persistent vector collections for FAQs and Policy Documents.
    """

    def __init__(self, persist_directory: Optional[str] = None):
        self.persist_directory = persist_directory or config.CHROMA_PERSIST_DIR
        Path(self.persist_directory).mkdir(parents=True, exist_ok=True)

        logger.info(f"Initializing persistent ChromaDB client at: {self.persist_directory}")
        self.client = chromadb.PersistentClient(path=self.persist_directory)
        self._query_cache = OrderedDict()

        # 1. Initialize isolated collections
        self.faq_collection = self.client.get_or_create_collection(
            name="faq_collection",
            metadata={"hnsw:space": "cosine"}
        )

        self.document_collection = self.client.get_or_create_collection(
            name="document_collection",
            metadata={"hnsw:space": "cosine"}
        )

    def get_collection(self, name: str):
        return self.client.get_or_create_collection(name=name, metadata={"hnsw:space": "cosine"})

    def _cache_get(self, kind, collection_name, query, top_k):
        key = (kind, collection_name, " ".join(query.lower().split()), top_k)
        if key not in self._query_cache:
            return None
        self._query_cache.move_to_end(key)
        return deepcopy(self._query_cache[key])

    def _cache_set(self, kind, collection_name, query, top_k, value):
        key = (kind, collection_name, " ".join(query.lower().split()), top_k)
        self._query_cache[key] = deepcopy(value)
        self._query_cache.move_to_end(key)
        while len(self._query_cache) > 512:
            self._query_cache.popitem(last=False)

    def index_faqs(self, faqs: List[Dict[str, Any]], force_reindex: bool = False, collection_name: str = "faq_collection") -> int:
        """
        Indexes FAQ items into faq_collection.
        Skips re-indexing if collection is already populated (unless force_reindex=True).

        Args:
            faqs: List of FAQ dictionaries (id, question, answer, category).
            force_reindex: If True, clears collection and re-indexes.

        Returns:
            Number of indexed FAQs.
        """
        self._query_cache = OrderedDict((key, value) for key, value in self._query_cache.items() if not (key[0] == "faq" and key[1] == collection_name))
        collection = self.get_collection(collection_name)
        existing_count = collection.count()
        if existing_count > 0 and not force_reindex:
            logger.info(f"FAQ collection already contains {existing_count} records. Skipping re-indexing.")
            return existing_count

        if force_reindex and existing_count > 0:
            logger.info("Force re-indexing FAQ collection...")
            # Recreate collection
            self.client.delete_collection(collection_name)
            collection = self.get_collection(collection_name)

        if not faqs:
            logger.warning("No FAQs provided to index.")
            return 0

        logger.info(f"Generating embeddings for {len(faqs)} FAQs...")
        questions = [item["question"] for item in faqs]
        embeddings = embedding_manager.embed_documents(questions)

        ids = [str(item["id"]) for item in faqs]
        documents = [item["answer"] for item in faqs]
        metadatas = [
            {
                "question": item["question"],
                "answer": item["answer"],
                "category": item["category"],
                "faq_id": str(item["id"]),
            }
            for item in faqs
        ]

        collection.add(
            ids=ids,
            embeddings=embeddings,
            documents=documents,
            metadatas=metadatas,
        )
        logger.info(f"Successfully indexed {len(faqs)} FAQs in ChromaDB 'faq_collection'.")
        return len(faqs)

    def index_documents(self, chunks: List[Any], force_reindex: bool = False, collection_name: str = "document_collection") -> int:
        """
        Indexes document chunks into document_collection.
        Skips re-indexing if collection is already populated (unless force_reindex=True).

        Args:
            chunks: List of Document chunk objects.
            force_reindex: If True, clears collection and re-indexes.

        Returns:
            Number of indexed text chunks.
        """
        self._query_cache = OrderedDict((key, value) for key, value in self._query_cache.items() if not (key[0] == "docs" and key[1] == collection_name))
        collection = self.get_collection(collection_name)
        existing_count = collection.count()
        if existing_count > 0 and not force_reindex:
            logger.info(f"Document collection already contains {existing_count} records. Skipping re-indexing.")
            return existing_count

        if force_reindex and existing_count > 0:
            logger.info("Force re-indexing Document collection...")
            self.client.delete_collection(collection_name)
            collection = self.get_collection(collection_name)

        if not chunks:
            logger.warning("No document chunks provided to index.")
            return 0

        logger.info(f"Generating embeddings for {len(chunks)} document chunks...")
        texts = [chunk.page_content for chunk in chunks]
        embeddings = embedding_manager.embed_documents(texts)

        ids = [f"doc_chunk_{i}" for i in range(len(chunks))]
        metadatas = [
            {
                "source": getattr(chunk, "metadata", {}).get("source", "unknown"),
                "file_type": getattr(chunk, "metadata", {}).get("file_type", "txt"),
            }
            for chunk in chunks
        ]

        collection.add(
            ids=ids,
            embeddings=embeddings,
            documents=texts,
            metadatas=metadatas,
        )
        logger.info(f"Successfully indexed {len(chunks)} document chunks in ChromaDB 'document_collection'.")
        return len(chunks)

    def _refresh_document_collection(self) -> None:
        """Reopen the named collection after another process recreates it."""
        self.document_collection = self.client.get_or_create_collection(
            name="document_collection",
            metadata={"hnsw:space": "cosine"},
        )

    def search_faqs(self, query: str, top_k: int = 1, collection_name: str = "faq_collection") -> List[Dict[str, Any]]:
        """
        Performs vector similarity search on the FAQ collection.

        Args:
            query: User search query.
            top_k: Number of top matches to return.

        Returns:
            List of match dictionaries containing question, answer, category, and similarity_score (0.0 to 1.0).
        """
        cached = self._cache_get("faq", collection_name, query, top_k)
        if cached is not None:
            return cached
        collection = self.get_collection(collection_name)
        if not query or collection.count() == 0:
            return []

        query_embedding = embedding_manager.embed_query(query)
        results = collection.query(
            query_embeddings=[query_embedding],
            n_results=min(max(top_k * 3, top_k), collection.count()),
            include=["documents", "metadatas", "distances"],
        )

        matches = []
        if results and results.get("ids") and results["ids"][0]:
            for i in range(len(results["ids"][0])):
                distance = results["distances"][0][i]
                # Convert Cosine Distance to Cosine Similarity score
                similarity = max(0.0, min(1.0, 1.0 - distance))
                metadata = results["metadatas"][0][i]

                matches.append({
                    "id": results["ids"][0][i],
                    "question": metadata.get("question", ""),
                    "answer": metadata.get("answer", results["documents"][0][i]),
                    "category": metadata.get("category", "general"),
                    "similarity_score": round(float(similarity), 4),
                    "distance": round(float(distance), 4),
                })

        ranked = self._hybrid_rank(query, matches, lambda item: item["question"] + " " + item["answer"], top_k)
        for item in ranked:
            item["semantic_score"] = item["similarity_score"]
            item["similarity_score"] = item["hybrid_score"]
        self._cache_set("faq", collection_name, query, top_k, ranked)
        return ranked

    @staticmethod
    def _hybrid_rank(query, matches, text_getter, top_k):
        if not matches:
            return matches[:top_k]
        tokens = lambda text: re.findall(r"\w+", text.lower())
        corpus = [tokens(text_getter(item)) for item in matches]
        if BM25Okapi:
            scores = BM25Okapi(corpus).get_scores(tokens(query))
        else:
            query_terms = set(tokens(query))
            scores = [sum(term in document for term in query_terms) for document in corpus]
        min_score = min(scores) if len(scores) else 0.0
        max_score = max(scores) if len(scores) else 0.0
        query_tokens = set(tokens(query))
        for index, item in enumerate(matches):
            semantic = item["similarity_score"]
            bm25 = ((scores[index] - min_score) / (max_score - min_score)) if max_score > min_score else 0.0
            document_tokens = set(corpus[index])
            keyword_overlap = len(query_tokens & document_tokens) / len(query_tokens) if query_tokens else 0.0
            lexical = max(bm25, keyword_overlap)
            item["hybrid_score"] = round(0.55 * semantic + 0.45 * lexical, 4)
        return sorted(matches, key=lambda item: item["hybrid_score"], reverse=True)[:top_k]

    def search_documents(self, query: str, top_k: int = 4, collection_name: str = "document_collection") -> List[Dict[str, Any]]:
        """
        Performs vector similarity search on the Document collection for RAG.

        Args:
            query: User search query.
            top_k: Number of top document chunks to retrieve.

        Returns:
            List of match dictionaries containing page_content, metadata, and similarity_score.
        """
        if not query:
            return []
        cached = self._cache_get("docs", collection_name, query, top_k)
        if cached is not None:
            return cached

        try:
            collection = self.get_collection(collection_name)
            collection_count = collection.count()
        except Exception as error:
            if "does not exist" not in str(error).lower():
                raise
            logger.warning("Document collection handle is stale; reopening it.")
            collection = self.get_collection(collection_name)
            collection_count = collection.count()

        if collection_count == 0:
            return []

        query_embedding = embedding_manager.embed_query(query)
        results = collection.query(
            query_embeddings=[query_embedding],
            n_results=min(max(top_k * 3, top_k), collection_count),
            include=["documents", "metadatas", "distances"],
        )

        matches = []
        if results and results.get("ids") and results["ids"][0]:
            for i in range(len(results["ids"][0])):
                distance = results["distances"][0][i]
                similarity = max(0.0, min(1.0, 1.0 - distance))

                matches.append({
                    "id": results["ids"][0][i],
                    "page_content": results["documents"][0][i],
                    "metadata": results["metadatas"][0][i],
                    "similarity_score": round(float(similarity), 4),
                    "distance": round(float(distance), 4),
                })

        ranked = self._hybrid_rank(query, matches, lambda item: item["page_content"], top_k)
        self._cache_set("docs", collection_name, query, top_k, ranked)
        return ranked


# Global VectorStore Singleton Instance
vector_store = VectorStoreManager()
