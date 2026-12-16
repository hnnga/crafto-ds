from abc import ABC, abstractmethod
from typing import Any, Dict


class BaseAgent(ABC):
    @abstractmethod
    def run(self, *args, **kwargs) -> Dict[str, Any]:
        ...
