import json
import uuid
from datetime import datetime
from config.settings import Paths


class ChatRepository:
    """Handles reading and writing chat metadata to the filesystem."""

    def __init__(self, user_id: str):
        self.user_dir = Paths.USERS / user_id
        self.meta_file = self.user_dir / "chats_meta.json"
        self.user_dir.mkdir(parents=True, exist_ok=True)

    def get_all(self) -> list:
        """Returns all chats sorted by most recently updated."""
        if not self.meta_file.exists():
            return []

        with open(self.meta_file, "r", encoding="utf-8") as f:
            chats = json.load(f)

        return sorted(chats, key=lambda x: x.get("updated_at", ""), reverse=True)

    def save_all(self, chats: list) -> None:
        """Overwrites the metadata file with the given chats list."""
        with open(self.meta_file, "w", encoding="utf-8") as f:
            json.dump(chats, f, indent=2, ensure_ascii=False)

    def add(self, title: str) -> str:
        """Adds a new chat and returns its generated ID."""
        chat_id = str(uuid.uuid4())
        now = datetime.now().isoformat()

        new_chat = {
            "chat_id": chat_id,
            "title": title,
            "created_at": now,
            "updated_at": now,
            "message_count": 0,
        }

        chats = self.get_all()
        chats.append(new_chat)
        self.save_all(chats)

        return chat_id

    def update(
        self, chat_id: str, title: str = None, increment_messages: bool = False
    ) -> None:
        """Updates metadata for an existing chat, or creates it if it does not exist."""
        chats = self.get_all()

        for chat in chats:
            if chat["chat_id"] == chat_id:
                if title:
                    chat["title"] = title
                if increment_messages:
                    chat["message_count"] = chat.get("message_count", 0) + 1
                chat["updated_at"] = datetime.now().isoformat()
                break
        else:
            chats.append(
                {
                    "chat_id": chat_id,
                    "title": title or "Untitled chat",
                    "created_at": datetime.now().isoformat(),
                    "updated_at": datetime.now().isoformat(),
                    "message_count": 1 if increment_messages else 0,
                }
            )

        self.save_all(chats)

    def delete(self, chat_id: str) -> None:
        """Removes a chat from the metadata file."""

        chats = self.get_all()
        self.save_all([chat for chat in chats if chat["chat_id"] != chat_id])

    def get_by_id(self, chat_id: str) -> dict | None:
        """Returns metadata for a specific chat, or None if not found."""

        return next(
            (chat for chat in self.get_all() if chat["chat_id"] == chat_id), None
        )
