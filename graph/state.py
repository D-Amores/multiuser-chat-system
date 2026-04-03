# graph/state.py
from typing import List, Optional, Dict, Any, Annotated
from typing_extensions import TypedDict
from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages


class MemoryState(TypedDict):
    """Extended state that combines LangGraph messages with vector memory."""

    messages: Annotated[List[BaseMessage], add_messages]
    vector_memories: List[str]
    user_profile: Dict[str, Any]
    last_memory_extraction: Optional[str]
