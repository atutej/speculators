"""Request teacher hidden states ahead of the dataloader.

Each dataloader worker generates one sample at a time, so the teacher sees at most
one request per worker and idles while workers read and collate. The main process
pulls batches from the sampler in order, so it can send requests for samples the
workers will reach soon. Each request's handle goes into a table shared with the
workers. A worker takes the handle and only reads the hidden states, which the
teacher keeps in its store until then.
"""

from __future__ import annotations

import logging
import multiprocessing
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING, Any

import openai

from speculators.data_generation.vllm_client import generate_hidden_states

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator, MutableMapping

    from speculators.train.data import ArrowDataset

logger = logging.getLogger("speculators")

# Table value while a request is in flight.
PENDING = ""
_POLL_SECONDS = 0.05


class GenerationLookahead:
    """Keep ``depth`` samples requested beyond the batches handed to the dataloader.

    The dataloader itself already holds ``num_workers * prefetch_factor`` batches,
    so the teacher sees those plus ``depth`` samples in flight.
    """

    def __init__(self, dataset: ArrowDataset, depth: int):
        if depth <= 0:
            raise ValueError(f"Lookahead depth must be positive, got {depth}")
        self.dataset = dataset
        self.depth = depth
        # Spawned dataloader workers reach the table through this manager.
        self._manager = multiprocessing.get_context("spawn").Manager()
        self.handles: MutableMapping[int, str] = self._manager.dict()
        self._executor = ThreadPoolExecutor(
            max_workers=depth, thread_name_prefix="generation-lookahead"
        )
        self._client_lock = threading.Lock()
        self._client: tuple[openai.OpenAI, str] | None = None
        dataset.prefetched_handles = self.handles

    def iterate(self, batches: Iterable[Any]) -> Iterator[Any]:
        """Yield ``batches`` in order after requesting each one's samples."""

        source = iter(batches)
        pending: deque[Any] = deque()
        requested = 0

        def request_ahead() -> None:
            nonlocal requested
            while requested < self.depth:
                batch = next(source, None)
                if batch is None:
                    return
                for index in batch:
                    self._submit(int(index))
                pending.append(batch)
                requested += len(batch)

        request_ahead()
        while pending:
            batch = pending.popleft()
            requested -= len(batch)
            request_ahead()
            yield batch

    def _submit(self, index: int) -> None:
        self.handles[index] = PENDING
        self._executor.submit(self._request, index)

    def _client_and_model(self) -> tuple[openai.OpenAI, str]:
        with self._client_lock:
            if self._client is None:
                client = openai.OpenAI(
                    base_url=self.dataset.vllm_endpoint, api_key="EMPTY", max_retries=0
                )
                model = self.dataset.model or client.models.list().data[0].id
                self._client = (client, model)
            return self._client

    def _request(self, index: int) -> None:
        # Imported here to avoid a cycle: data.py takes handles from this table.
        from speculators.train.data import build_client_item  # noqa: PLC0415

        try:
            client, model = self._client_and_model()
            self.handles[index] = generate_hidden_states(
                client,
                model,
                build_client_item(self.dataset.data[index]),
                timeout=self.dataset.request_timeout,
                max_retries=self.dataset.max_retries,
            )
        except Exception as error:  # noqa: BLE001
            # The worker finds no entry and generates the sample itself.
            logger.warning("Lookahead request for sample %d failed: %s", index, error)
            self.handles.pop(index, None)


def take_prefetched_handle(
    handles: MutableMapping[int, str] | None, index: int, timeout: float | None
) -> str | None:
    """Return the handle requested ahead for ``index``, or None to generate it now.

    Waits while the request is in flight. A missing entry means no lookahead or a
    failed request; a request still pending after ``timeout`` is left to finish.
    """
    if handles is None:
        return None
    deadline = None if timeout is None else time.monotonic() + timeout
    while True:
        handle = handles.get(index)
        if handle is None:
            return None
        if handle != PENDING:
            handles.pop(index, None)
            return handle
        if deadline is not None and time.monotonic() > deadline:
            return None
        time.sleep(_POLL_SECONDS)
