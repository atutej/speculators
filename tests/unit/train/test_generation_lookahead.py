import threading

import numpy as np
import pytest

import speculators.train.data as data_module
from speculators.train.distributed_batch_sampler import (
    MultipackDistributedBatchSamplerV2,
)
from speculators.train.generation_lookahead import (
    PENDING,
    GenerationLookahead,
    take_prefetched_handle,
)
from tests.unit.train.test_data import (
    _make_generation_dataset,
    _SequenceTransfer,
    _valid_generated_sample,
)


class _RecordingLookahead(GenerationLookahead):
    """Lookahead that records requests instead of calling a server."""

    def __init__(self, depth: int):
        self.depth = depth
        self.events: list[tuple[str, int]] = []

    def _submit(self, index: int) -> None:
        self.events.append(("request", index))


def test_lookahead_requests_samples_before_their_batch_is_yielded():
    lookahead = _RecordingLookahead(depth=3)
    batches = [np.array([0, 1]), np.array([2]), np.array([3, 4]), np.array([5])]

    for batch in lookahead.iterate(batches):
        lookahead.events.append(("yield", int(batch[0])))

    yielded = [batch for kind, batch in lookahead.events if kind == "yield"]
    assert yielded == [0, 2, 3, 5]
    requested = [index for kind, index in lookahead.events if kind == "request"]
    assert requested == [0, 1, 2, 3, 4, 5]
    # When batch [0, 1] is handed out, the next batches are already requested:
    # three samples stay requested beyond the yielded ones.
    first_yield = lookahead.events.index(("yield", 0))
    assert {("request", 2), ("request", 3), ("request", 4)} <= set(
        lookahead.events[:first_yield]
    )


def test_sampler_keeps_its_batches_and_resume_slice_with_lookahead():
    sampler = MultipackDistributedBatchSamplerV2(
        batch_max_length=8, lengths=[4, 4, 4, 4, 4, 4], num_replicas=1, rank=0
    )
    plain = [batch.tolist() for batch in sampler]
    sampler.lookahead = _RecordingLookahead(depth=2)

    assert [batch.tolist() for batch in sampler] == plain
    # Mid-epoch resume slices the cached batch list; the lookahead must follow it.
    sampler._cached_generated_batches = (0, sampler._generate_batches(0)[1:])
    assert [batch.tolist() for batch in sampler] == plain[1:]


def test_worker_reads_a_prefetched_handle_instead_of_generating(tmp_path, monkeypatch):
    transfer = _SequenceTransfer([_valid_generated_sample()])
    dataset = _make_generation_dataset(tmp_path, transfer)
    dataset.prefetched_handles = {0: "prefetched"}

    def fail(*_args, **_kwargs):
        raise AssertionError("the worker should not send its own request")

    monkeypatch.setattr(data_module, "generate_hidden_states", fail)

    item = dataset[0]

    assert isinstance(item, dict)
    assert transfer.deleted == ["prefetched"]
    assert dataset.prefetched_handles == {}


def test_worker_generates_itself_when_no_request_was_sent(tmp_path, monkeypatch):
    transfer = _SequenceTransfer([_valid_generated_sample()])
    dataset = _make_generation_dataset(tmp_path, transfer)
    dataset.prefetched_handles = {}
    monkeypatch.setattr(
        data_module, "generate_hidden_states", lambda *_args, **_kwargs: "fresh"
    )

    assert isinstance(dataset[0], dict)
    assert transfer.deleted == ["fresh"]


def test_taking_a_handle_waits_for_a_request_in_flight():
    handles = {7: PENDING}
    finish = threading.Timer(0.2, lambda: handles.__setitem__(7, "done"))
    finish.start()

    assert take_prefetched_handle(handles, 7, timeout=5) == "done"
    assert 7 not in handles


@pytest.mark.parametrize("handles", [None, {}])
def test_no_lookahead_entry_means_generate_now(handles):
    assert take_prefetched_handle(handles, 3, timeout=1) is None
