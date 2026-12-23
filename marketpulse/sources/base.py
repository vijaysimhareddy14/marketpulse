from __future__ import annotations

from abc import ABC, abstractmethod
from datetime import datetime

from ..models import Article


class NewsSource(ABC):
    """A provider of headlines. Implementations store title, link and
    metadata only; full article text is never copied or republished."""

    name: str = "base"

    @abstractmethod
    def fetch(self, since: datetime | None = None) -> list[Article]:
        ...
