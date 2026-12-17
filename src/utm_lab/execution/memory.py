"""In-memory export storage with atomic publication."""


class InMemoryStorage:
    """Publish only after the full payload is accepted. Failed calls leave no key."""

    def __init__(self) -> None:
        self._objects: dict[str, bytes] = {}
        self.publish_count = 0

    def publish(self, storage_key: str, content: bytes) -> None:
        staged = bytes(content)
        self._objects[storage_key] = staged
        self.publish_count += 1

    def read(self, storage_key: str) -> bytes | None:
        return self._objects.get(storage_key)
