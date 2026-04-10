from langchain_classic.retrievers.multi_query import MultiQueryRetriever
from langchain_core.output_parsers import PydanticOutputParser, StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, PromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_deepseek import ChatDeepSeek

from config.settings import LLMConfig, MemoryConfig
from domain.models.memory import ExtractedMemory
from infrastructure.chromadb.vector_store import VectorStore


class MemoryExtractionService:
    """Handles intelligent extraction of important memories from user messages."""

    def __init__(self):
        self._llm = self._build_llm()
        self._parser = self._build_parser()
        self.extraction_chain = self._build_chain()

    def _build_llm(self) -> ChatDeepSeek:
        """Builds the LLM used for memory extraction."""
        return ChatDeepSeek(
            model=LLMConfig.CHAT_MODEL,
            temperature=0,
            api_key=LLMConfig.DEEPSEEK_API_KEY,
        )

    def _build_parser(self) -> PydanticOutputParser:
        """Builds the output parser based on ExtractedMemory schema."""
        return PydanticOutputParser(pydantic_object=ExtractedMemory)

    def _build_prompt(self) -> PromptTemplate:
        """Builds the extraction prompt template."""
        categories = ", ".join(MemoryConfig.CATEGORIES)
        return PromptTemplate(
            template="""Analyze the following user message and determine if it contains
            important information that should be remembered.

            Available categories: {categories}

            User message: "{user_message}"

            If the message contains important information, extract ONE memory (the most important one).
            If it contains nothing relevant to remember, respond with category "none".

            {format_instructions}""",
            input_variables=["user_message"],
            partial_variables={
                "format_instructions": self._parser.get_format_instructions(),
                "categories": categories,
            },
        )

    def _build_chain(self):
        """Builds the full extraction chain: prompt | llm | parser."""
        return self._build_prompt() | self._llm | self._parser

    def retrieve(self, query: str, vector_store: VectorStore) -> str:
        """Uses MultiQueryRetriever and LLM to find and synthesize relevant memories."""

        multi_retriever = MultiQueryRetriever.from_llm(
            retriever=vector_store.store.as_retriever(
                search_kwargs={"k": MemoryConfig.MAX_VECTOR_RESULTS}
            ),
            llm=self._llm,
        )

        prompt = ChatPromptTemplate.from_template("""
            You are a memory assistant. Based on the stored memories below,
            find information relevant to the query.
            Return only relevant facts, concise and direct.
            If nothing is relevant, respond with 'No relevant memories found.'

            Memories:
            {context}

            Query: {query}
            """)

        chain = (
            {"context": multi_retriever, "query": RunnablePassthrough()}
            | prompt
            | self._llm
            | StrOutputParser()
        )

        return chain.invoke(query)

    def extract_and_store(self, user_message: str, vector_store: VectorStore) -> bool:
        """Extracts important info from a message and stores it in ChromaDB."""
        try:
            memory = self.extraction_chain.invoke({"user_message": user_message})

            if memory.category == "none" or memory.importance < 2:
                return False

            memory_id = vector_store.save(
                text=memory.content,
                metadata={
                    "category": memory.category,
                    "importance": memory.importance,
                    "original_message": user_message[:200],
                },
            )
            return bool(memory_id)

        except Exception:
            return self._manual_extract_and_store(user_message, vector_store)

    def _manual_extract_and_store(
        self, user_message: str, vector_store: VectorStore
    ) -> bool:
        """Fallback memory extraction using keyword rules when LLM is unavailable."""
        message_lower = user_message.lower()

        rules = [
            (
                ["me llamo", "mi nombre es", "soy"],
                "personal",
                f"Personal info: {user_message}",
            ),
            (
                ["trabajo en", "trabajo como"],
                "professional",
                f"Professional info: {user_message}",
            ),
            (
                ["me gusta", "prefiero", "odio"],
                "preferences",
                f"Preference: {user_message}",
            ),
            (
                ["importante", "recuerda", "no olvides"],
                "important_facts",
                f"Important fact: {user_message}",
            ),
        ]

        for phrases, category, content in rules:
            if any(phrase in message_lower for phrase in phrases):
                memory_id = vector_store.save(content, {"category": category})
                return bool(memory_id)

        return False
