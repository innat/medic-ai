from argparse import Namespace
from types import SimpleNamespace

import keras
import numpy as np
import pytest
from keras import ops

from benchmarks.trainer_benchmark.nnunet.inference import nnunet_mirror_scaling as benchmark
from benchmarks.trainer_benchmark.nnunet.inference.nnunet_upstream_stitch_profile import (
    profile_stitch,
)


def test_mirror_scaling_alternates_warm_order_and_checks_score_replay():
    order = []

    def predict(mode):
        order.append(mode)
        score = np.array([1 if mode == "no_tta" else 2], dtype=np.float32)
        return score, {"tile_s": float(score[0])}

    result = benchmark.paired_windows(predict, repeats=2, device="cpu")
    assert order == ["no_tta", "mirror", "no_tta", "mirror", "mirror", "no_tta"]
    assert result["max_warm_score_error"] == {"no_tta": 0.0, "mirror": 0.0}
    assert result["median_warm"]["mirror"]["tile_s"] == 2.0


@pytest.mark.skipif(keras.config.backend() != "torch", reason="Upstream uses Torch tensors.")
def test_upstream_probe_runs_native_windows_and_counts_mirror_views(tmp_path, monkeypatch):
    pytest.importorskip("nnunetv2")
    from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor

    size = (8, 8, 8)
    monkeypatch.setattr(benchmark, "PATCH", size)
    predictor = nnUNetPredictor(
        device=ops.convert_to_tensor(0).device, perform_everything_on_device=False, allow_tqdm=False
    )
    inputs = keras.Input(shape=(4, *size))
    predictor.network = keras.Model(inputs, inputs[:, :3])
    predictor.configuration_manager = SimpleNamespace(
        patch_size=size, configuration={"architecture": {"network_class_name": "test"}}
    )
    predictor.dataset_json = {"channel_names": dict(zip(map(str, range(4)), benchmark._MODALITIES))}
    predictor.label_manager = SimpleNamespace(num_segmentation_heads=3)
    predictor.allowed_mirroring_axes = benchmark.MIRROR_AXES
    image = np.ones((4, 9, 9, 9), dtype=np.float32)
    image[:, 3, 4, :] = 2
    provenance = {"case_id": benchmark.CASE, "checkpoint_sha256": "test"}
    monkeypatch.setattr(benchmark, "load_frozen_case", lambda *_: (predictor, image, provenance))

    report = benchmark.upstream_arm(
        Namespace(
            artifacts=tmp_path, dataset_root=tmp_path, shared=tmp_path, device="cpu", repeats=2
        )
    )

    assert len(report["grid"]["starts"]) == 8
    assert report["max_warm_score_error"] == {"no_tta": 0.0, "mirror": 0.0}
    assert report["tile_ready_trace"]["no_tta"]["samples"][0]["forward_counts"] == [1] * 8
    assert report["tile_ready_trace"]["mirror"]["samples"][0]["forward_counts"] == [8] * 8

    source = ops.convert_to_tensor(image)
    replay = profile_stitch(predictor, source, tiles=8, repeats=2)
    assert replay["capture_score_error"] == replay["replay_max_score_error"] == 0
    assert len(replay["samples_s"]["frozen_tile_replay"]) == 2
    assert all(row["error"] == 0 for row in replay["synchronized_trace"])
