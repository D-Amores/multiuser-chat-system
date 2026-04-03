# domain/models/memory.py
from pydantic import BaseModel, Field


class ExtractedMemory(BaseModel):
    """Structured model for memory extracted by the LLM."""

    category: str = Field(
        description="Category: personal, professional, preferences, important_facts"
    )
    content: str = Field(description="Memory content")
    importance: int = Field(description="Importance from 1 to 5", ge=1, le=5)
