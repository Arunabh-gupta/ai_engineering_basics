from __future__ import annotations


class FakeRedis:
    """Small in-memory subset of Redis used by unit tests."""

    def __init__(self) -> None:
        self.values: dict[str, str] = {}
        self.sets: dict[str, set[str]] = {}

    def set(self, key: str, value: str, ex: int | None = None) -> bool:
        self.values[key] = value
        return True

    def get(self, key: str) -> str | None:
        return self.values.get(key)

    def delete(self, *keys: str) -> int:
        deleted = 0
        for key in keys:
            if key in self.values:
                del self.values[key]
                deleted += 1
            if key in self.sets:
                del self.sets[key]
                deleted += 1
        return deleted

    def sadd(self, key: str, value: str) -> int:
        members = self.sets.setdefault(key, set())
        before = len(members)
        members.add(value)
        return int(len(members) > before)

    def smembers(self, key: str) -> set[str]:
        return set(self.sets.get(key, set()))

    def srem(self, key: str, value: str) -> int:
        members = self.sets.get(key, set())
        if value not in members:
            return 0
        members.remove(value)
        return 1

    def scard(self, key: str) -> int:
        return len(self.sets.get(key, set()))
