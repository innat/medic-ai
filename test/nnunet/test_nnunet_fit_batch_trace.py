import numpy as np
import pytest

from benchmarks.nnunet_fit_batches import BatchTrace, replay_dataset

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("deep_supervision", [False, True], ids=["array", "heads"])
def test_replay_records_only_consumed_batches_in_order(tmp_path, deep_supervision):
    pytest.importorskip("grain")
    images = np.arange(2 * 6 * 8, dtype=np.float32).reshape(2, 6, 8, 1)
    labels = (images > 10).astype(np.int32)
    targets = {"final": labels, "aux_0": labels[:, ::2, ::2]} if deep_supervision else labels
    batches = [(images + i, targets) for i in range(3)]
    capture_dir = tmp_path / "capture"
    trace = BatchTrace(capture_dir)

    def take_batch(state, iterator):
        return state, next(iterator)

    train_step = trace.wrap(take_batch, "train")
    input_batches = iter(batches)
    for expected in batches[:2]:
        state, consumed = train_step("state", input_batches)
        assert state == "state"
        assert consumed is expected
    assert next(input_batches) is batches[-1]
    assert trace.digests["validation"] == []
    assert len(trace.digests["train"]) == 2
    assert trace.digests["train"][0]["image"] != trace.digests["train"][1]["image"]

    replay = iter(replay_dataset(capture_dir, "train", 2, num_threads=1))
    replay_trace = BatchTrace()
    replay_step = replay_trace.wrap(take_batch, "train")
    for _ in range(2):
        replay_step(None, replay)
    assert replay_trace.digests == trace.digests
    with pytest.raises(ValueError, match="3 consecutive"):
        replay_dataset(capture_dir, "train", 3, num_threads=1)
