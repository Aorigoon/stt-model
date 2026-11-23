"""Streaming transducer model: shared Conformer encoder + language adapters
+ RNN-T prediction network + joint network."""

from .transducer import StreamingTransducer

__all__ = ["StreamingTransducer"]
