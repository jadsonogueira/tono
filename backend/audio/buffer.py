"""Ring buffer simples de PCM float32."""

import numpy as np


class RingBuffer:
    def __init__(self, capacity: int):
        self.capacity = capacity
        self.data = np.zeros(capacity, dtype=np.float32)
        self.filled = 0

    def push(self, samples: np.ndarray) -> None:
        n = len(samples)
        if n >= self.capacity:
            self.data[:] = samples[-self.capacity:]
            self.filled = self.capacity
            return
        # desloca para a esquerda e anexa no fim
        self.data[:-n] = self.data[n:]
        self.data[-n:] = samples
        self.filled = min(self.capacity, self.filled + n)

    def latest(self, n: int) -> np.ndarray:
        n = min(n, self.filled)
        if n == 0:
            return np.zeros(0, dtype=np.float32)
        return self.data[-n:]
