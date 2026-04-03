from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings
from config.settings import LLMConfig, Paths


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
