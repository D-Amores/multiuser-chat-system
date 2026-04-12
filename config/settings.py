import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()


class Paths:
    BASE = Path(__file__).resolve().parent.parent
    DATA = BASE / "data"
    USERS = BASE / "users"
    CHROMA = DATA / "chroma"

    @classmethod
    def create_dirs(cls):
        """Creates all required directories if they do not exist."""
        for path in [cls.DATA, cls.USERS, cls.CHROMA]:
            path.mkdir(parents=True, exist_ok=True)


class LLMConfig:
    CHAT_MODEL = os.getenv("CHAT_MODEL", "deepseek-chat")
    CHAT_TEMPERATURE = float(os.getenv("CHAT_TEMPERATURE", "0.3"))
    DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY", "")

    EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")
    OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")


class MemoryConfig:
    MAX_VECTOR_RESULTS = int(os.getenv("MAX_VECTOR_RESULTS", "3"))
    CATEGORIES = [
        "personal",
        "profesional",
        "preferencias",
        "hechos_importantes",
    ]


class UIConfig:
    PAGE_TITLE = "Chat Multi-Usuario con Memoria Avanzada"
    PAGE_ICON = "🤖"


Paths.create_dirs()
