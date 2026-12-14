"""Latency logging: time to first byte for every service, on every turn."""

from __future__ import annotations

from collections import defaultdict

from loguru import logger
from pipecat.frames.frames import MetricsFrame
from pipecat.metrics.metrics import TTFBMetricsData
from pipecat.observers.base_observer import BaseObserver, FramePushed


class TTFBLogger(BaseObserver):
    """Logs each service's time to first byte and keeps the values per service.

    Pipecat emits a ``MetricsFrame`` when metrics are enabled on the pipeline
    worker. This observer picks out the TTFB entries, logs one line each, and
    records them so a caller (the smoke test, a future eval) can read them.
    """

    def __init__(self) -> None:
        super().__init__(observe_every_push=False)
        self.ttfb: dict[str, list[float]] = defaultdict(list)
        # Every value in the order it came, with the processor that reported it.
        self.in_order: list[tuple[str, float]] = []

    async def on_push_frame(self, data: FramePushed) -> None:
        if not isinstance(data.frame, MetricsFrame):
            return
        for item in data.frame.data:
            # Services report a zero TTFB when a measurement is reset; skip those.
            if isinstance(item, TTFBMetricsData) and item.value > 0:
                self.ttfb[item.processor].append(item.value)
                self.in_order.append((item.processor, item.value))
                model = f" ({item.model})" if item.model else ""
                logger.info(f"TTFB {item.processor}{model}: {item.value:.3f}s")

    def first(self, processor_prefix: str) -> float | None:
        """The first TTFB recorded by a processor whose name starts with the prefix."""
        for name, values in self.ttfb.items():
            if name.startswith(processor_prefix) and values:
                return values[0]
        return None
