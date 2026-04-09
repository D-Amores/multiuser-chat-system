import uuid
from datetime import datetime

from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings

from config.settings import LLMConfig, MemoryConfig, Paths


class VectorStore:
    """Handles ChromaDB initialization and connection for a specific user."""

    def __init__(self, user_id: str):
        self.user_id = user_id
        self.collection_name = f"memory_{user_id}"
        self.chroma_path = str(Paths.CHROMA / user_id)
        self._embeddings = self._build_embeddings()
        self.store = self._init_store()

    def _build_embeddings(self) -> OpenAIEmbeddings:
        """Builds the embedding function using config values."""
        return OpenAIEmbeddings(
            model=LLMConfig.EMBEDDING_MODEL, api_key=LLMConfig.OPENAI_API_KEY
        )

    def _init_store(self) -> Chroma:
        """Initializes the ChromaDB vector store for the user."""
        return Chroma(
            collection_name=self.collection_name,
            embedding_function=self._embeddings,
            persist_directory=self.chroma_path,
        )

    def save(self, text: str, metadata: dict | None = None) -> str:
        """Saves a text with metadata into the vector store and returns its ID."""
        memory_id = str(uuid.uuid4())

        doc_metadata = metadata or {}
        doc_metadata.update(
            {
                "user_id": self.user_id,
                "timestamp": datetime.now().isoformat(),
                "memory_id": memory_id,
            }
        )

        self.store.add_texts(texts=[text], ids=[memory_id], metadatas=[doc_metadata])

        return memory_id

    def search(self, query: str, k: int = MemoryConfig.MAX_VECTOR_RESULTS) -> list:
        """Returns the most similar documents to the query from the vector store."""
        return self.store.similarity_search(query, k=k)

    def get_all(self) -> list:
        """Returns all memories stored in the vector store for this user."""
        results = self.store.get()

        if not results["documents"]:
            return []

        return [
            {
                "id": results["ids"][i],
                "content": results["documents"][i],
                "metadata": results["metadatas"][i] if results["metadatas"] else {},
            }
            for i in range(len(results["documents"]))
        ]
