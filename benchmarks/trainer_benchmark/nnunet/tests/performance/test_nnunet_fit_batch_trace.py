from contextlib import contextmanager

import keras
import numpy as np
import pytest

from benchmarks.trainer_benchmark.nnunet.common.nnunet_fit_batches import (
    BatchTrace,
    probe_jax_steps,
    probe_warm_jax_steps,
    replay_dataset,
)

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


def test_jax_probe_observes_only_first_consumed_batch():
    observed, records = [], []

    def step(_, iterator):
        return next(iterator), next(iterator)

    timed = probe_jax_steps(
        step, records, limit=2, ready=lambda _: None, observe_first_input=observed.append
    )
    assert timed(None, iter([1, 2])) == (1, 2)
    assert timed(None, iter([3, 4])) == (3, 4)
    assert observed == [1]
    assert [record["batches_read"] for record in records] == [2, 2]


def test_warm_probe_excludes_queued_work_and_only_fences_selected_calls():
    now, position = 0, (1, 4)
    records, waits = [], []

    def ready(value):
        nonlocal now
        waits.append(value)
        now += 5 if value == "state" else 7

    def input_batch():
        nonlocal now
        now += 2
        yield "data"

    def step(state, source):
        nonlocal now
        assert next(source) == "data"
        now += 3
        return "result"

    wrapped = probe_warm_jax_steps(
        step, records, stride=4, limit=1, position=lambda: position, ready=ready, clock=lambda: now
    )
    wrapped("state", input_batch())
    position = (2, 3)
    wrapped("state", input_batch())
    assert records == waits == []
    position = (2, 4)
    assert wrapped("state", input_batch()) == "result"
    assert waits == ["state", "result"]
    assert records == [
        {
            "epoch": 2,
            "batch": 4,
            "batches_read": 1,
            "preceding_wait_seconds": 5,
            "input_wait_seconds": 2,
            "dispatch_excluding_input_seconds": 3,
            "wait_after_dispatch_seconds": 7,
            "step_wall_seconds": 12,
        }
    ]
    wrapped("state", input_batch())
    assert len(records) == 1 and len(waits) == 2


def test_warm_loader_trace_reads_inputs_without_fencing_model_state():
    records = []
    position = (1, 2)

    @contextmanager
    def input_context():
        yield {"adapter_reads": ["consumed"]}

    def step(state, iterator):
        return state + next(iterator)

    observed = probe_warm_jax_steps(
        step,
        records,
        stride=1,
        limit=2,
        position=lambda: position,
        ready=None,
        input_context=input_context,
    )
    assert observed(2, iter([3])) == 5
    assert records == []
    position = (2, 1)
    iterator = iter([3, 4])
    assert observed(2, iterator) == 5
    assert next(iterator) == 4
    assert records[0]["batches_read"] == 1
    assert records[0]["loader_reads"] == [{"adapter_reads": ["consumed"]}]
    assert "preceding_wait_seconds" not in records[0]


def test_jax_probe_partitions_blocking_input_and_model_wall_without_extra_reads():
    now = 0
    records, events = [], []

    def input_batches():
        nonlocal now
        for value in ("first", "second", "last"):
            now += 2
            events.append(value)
            yield value

    def step(state, iterator):
        nonlocal now
        value = next(iterator)
        now += 5
        return state, value

    def ready(result):
        nonlocal now
        events.append(("ready", result))
        now += 3

    @contextmanager
    def first_context():
        events.append("compile logging")
        yield

    timed = probe_jax_steps(
        step, records, limit=1, ready=ready, first_context=first_context, clock=lambda: now
    )
    source = iter(input_batches())
    assert timed("state", source) == ("state", "first")
    assert timed("state", source) == ("state", "second")
    assert next(source) == "last"
    assert events == ["compile logging", "first", ("ready", ("state", "first")), "second", "last"]
    assert records == [
        {
            "batches_read": 1,
            "input_wait_seconds": 2,
            "dispatch_excluding_input_seconds": 5,
            "wait_after_dispatch_seconds": 3,
            "step_wall_seconds": 10,
        }
    ]


def test_jax_probe_preserves_an_actual_keras_fit():
    if keras.config.backend() != "jax":
        pytest.skip("The probe wraps the Keras JAX training function.")
    import jax

    model = keras.Sequential([keras.Input((2,)), keras.layers.Dense(1)])
    model.compile(optimizer="sgd", loss="mse", jit_compile=True)
    records, warm = [], []

    class Observe(keras.callbacks.Callback):
        def on_train_begin(self, logs=None):
            self.original = self.model.train_function
            self.batches = 0
            step = probe_jax_steps(self.original, records, limit=1, ready=jax.block_until_ready)
            self.model.train_function = probe_warm_jax_steps(
                step,
                warm,
                stride=2,
                limit=1,
                position=lambda: (self.epoch, self.batches % 2 + 1),
                ready=jax.block_until_ready,
            )

        def on_epoch_begin(self, epoch, logs=None):
            self.epoch = epoch + 1

        def on_train_batch_end(self, batch, logs=None):
            self.batches += 1

        def on_train_end(self, logs=None):
            self.model.train_function = self.original

    inputs = np.full((4, 2), 0.25, dtype=np.float32)
    history = model.fit(
        inputs, inputs[:, :1], batch_size=2, callbacks=[Observe()], epochs=2, verbose=0
    )
    assert int(keras.ops.convert_to_numpy(model.optimizer.iterations)) == 4
    assert np.isfinite(history.history["loss"]).all()
    assert len(records) == 1 and records[0]["batches_read"] == 1
    assert [(r["epoch"], r["batch"], r["batches_read"]) for r in warm] == [(2, 2, 1)]
