from config.settings import Paths


class UserRepository:
    """Handles user persistence on the filesystem."""

    @staticmethod
    def get_all() -> list[str]:
        """Returns a sorted list of all existing user IDs."""
        if not Paths.USERS.exists():
            return []

        return sorted([item.name for item in Paths.USERS.iterdir() if item.is_dir()])

    @staticmethod
    def exists(user_id: str) -> bool:
        """Checks if a user directory exists."""
        return (Paths.USERS / user_id).exists()

    @staticmethod
    def create(user_id: str) -> None:
        """Creates the directory structure for a new user."""
        (Paths.USERS / user_id).mkdir(parents=True, exist_ok=True)
