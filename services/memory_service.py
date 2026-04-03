# services/memory_service.py
from langchain_deepseek import ChatDeepSeek
from domain.models.memory import ExtractedMemory
from config.settings import LLMConfig, MemoryConfig
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import PydanticOutputParser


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
