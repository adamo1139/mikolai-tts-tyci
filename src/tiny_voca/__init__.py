"""MikołAI Tyci Tyci — Polish speech synthesis."""

from .config import Config


__all__ = ["Config", "TinyVoca"]


def __getattr__(name):
    if name == "TinyVoca":
        from .model import TinyVoca
        return TinyVoca
    raise AttributeError(name)
