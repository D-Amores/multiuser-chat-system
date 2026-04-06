from langchain.prompts import PromptTemplate
from langchain_deepseek import ChatDeepSeek
from config.settings import LLMConfig
from infrastructure.persistence.chat_repository import ChatRepository


class ChatService:
    """Handles chat business logic."""

    def __init__(self, user_id: str):
        self.repository = ChatRepository(user_id)
        self._llm = ChatDeepSeek(
            model=LLMConfig.CHAT_MODEL,
            temperature=0,
            api_key=LLMConfig.DEEPSEEK_API_KEY,
        )

    def generate_title(self, first_message: str) -> str:
        """Generates a short title for a chat based on the first message."""
        prompt = PromptTemplate(
            template="""Generate a short title (4-5 words max) for a conversation that starts with:

            "{message}"

            The title must:
            - Be concise and descriptive
            - Capture the main topic
            - Be appropriate for a chat history
            - Not include quotes

            Title:""",
            input_variables=["message"],
        )

        chain = prompt | self._llm
        response = chain.invoke({"message": first_message[:200]})
        title = response.content.strip().strip('"').strip("'")
        return title if len(title) <= 50 else title[:47] + "..."

    def create_new_chat(self, first_message: str = "") -> str:
        """Creates a new chat and returns its ID."""
        title = self.generate_title(first_message) if first_message else "New chat"
        return self.repository.add(title)
