"""共享的 TX 到 RX 环回缓冲区。"""

from __future__ import annotations

from collections import deque

import numpy as np


class LoopbackBuffer:
    """TX 到 RX 的环回缓冲区，可选信道损伤。"""

    def __init__(self, channel_model: object | None = None, seed: int = 42):
        self._buffer: deque[np.ndarray] = deque()
        self._channel = channel_model
        self._rng = np.random.default_rng(seed)

    def push(self, samples: np.ndarray) -> None:
        """TX 端写入样本。"""
        sig = np.asarray(samples, dtype=np.complex64).ravel()
        if self._channel is not None:
            sig = np.asarray(self._channel.apply_awgn(sig), dtype=np.complex64)
        self._buffer.append(sig)

    def pull(self, n: int) -> np.ndarray:
        """RX 端读取最多 n 个样本。"""
        if not self._buffer:
            return np.array([], dtype=np.complex64)
        head = self._buffer[0]
        if len(head) <= n:
            self._buffer.popleft()
            return head
        out = head[:n]
        self._buffer[0] = head[n:]
        return out

    @property
    def available(self) -> int:
        return sum(len(samples) for samples in self._buffer)

    def clear(self) -> None:
        self._buffer.clear()
