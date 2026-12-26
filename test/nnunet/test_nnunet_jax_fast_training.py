import json

import keras
import numpy as np
import pytest

from medicai.trainers.nnunet import (
    CaseRecord,
    CrossValidationConfig,
    DatasetManifest,
    TaskSpec,
    nnUNetPipeline,
)
from medicai.trainers.nnunet import pipeline as pipeline_module
from medicai.trainers.nnunet.utils.config import NetworkConfig


@pytest.mark.unit
def test_fast_training_is_opt_in_and_limited_to_supported_geometry(tmp_path):
    with pytest.raises(ValueError, match="intensity_augmentation"):
        nnUNetPipeline(tmp_path, jax_fast_training=True)

    default = nnUNetPipeline(tmp_path, intensity_augmentation=True)
    fast = nnUNetPipeline(tmp_path, intensity_augmentation=True, jax_fast_training=True)
    cfg = NetworkConfig(patch_size=[8, 8, 8], pool_op_kernel_sizes=[[2, 2, 2]])
    assert not default._uses_jax_fast_training("3d_fullres", cfg)
    assert fast._uses_jax_fast_training("3d_fullres", cfg) == (keras.config.backend() == "jax")
    for configuration in ("2d", "3d_lowres", "3d_cascade_fullres"):
        assert not fast._uses_jax_fast_training(configuration, cfg)

    cfg.patch_size = [2, 8, 8]
    assert not fast._uses_jax_fast_training("3d_fullres", cfg)
    cfg.patch_size = [8, 8, 8]
    cfg.pool_op_kernel_sizes = [[1, 2, 2]]
    assert not fast._uses_jax_fast_training("3d_fullres", cfg)


@pytest.mark.integration
@pytest.mark.skipif(keras.config.backend() != "jax", reason="Tests the JAX training path.")
def test_fast_training_records_recipe_and_checkpoint_keeps_native_inference(tmp_path, monkeypatch):
    pytest.importorskip("grain")
    monkeypatch.setattr(pipeline_module, "_DEFAULT_STEPS_PER_EPOCH", 1)
    monkeypatch.setattr(pipeline_module, "_DEFAULT_VALIDATION_STEPS", 1)
    monkeypatch.setattr(pipeline_module, "_DEFAULT_NUM_THREADS", 1)
    rng = np.random.default_rng(21)
    cases = []
    for i in range(2):
        label = np.zeros((8, 8, 8), dtype=np.int16)
        label[2:6, 2:6, 2:6] = 1
        image = rng.uniform(0.5, 1.5, size=(8, 8, 8)).astype(np.float32) + label
        image_path, label_path = tmp_path / f"image_{i}.npy", tmp_path / f"label_{i}.npy"
        np.save(image_path, image)
        np.save(label_path, label)
        cases.append(CaseRecord(f"case_{i}", image_path, label_path, "DHW", (1, 1, 1)))

    pipe = nnUNetPipeline(tmp_path, intensity_augmentation=True, jax_fast_training=True)
    task = TaskSpec("binary", ["MR"], {"background": 0, "object": 1})
    DatasetManifest(task, cases, name="Fast3D").to_json(pipe.manifest_file)
    plan = pipe.plan()
    cfg = plan.get_configuration("3d_fullres")
    cfg.patch_size = [8, 8, 8]
    cfg.n_pooling = 2
    cfg.pool_op_kernel_sizes = [[2, 2, 2], [2, 2, 2]]
    cfg.conv_kernel_sizes = [[3, 3, 3]] * 3
    cfg.base_filters, cfg.max_filters, cfg.batch_size = 4, 8, 1
    plan.to_json(pipe.plan_path)
    pipe.set_configuration("3d_fullres")
    pipe.preprocess(configurations=["3d_fullres"], num_workers=1)

    pipe.compile(jit_compile=True)
    assert all(block.jax_shuffle_upsampling for block in pipe.template_model.decoder_blocks)
    history = pipe.train(cross_validation=CrossValidationConfig(n_folds=2), epochs=1, verbose=0)
    assert np.isfinite(history["loss"]).all()
    run = json.loads((pipe._compiled_trainer.output_dir / "training_run.json").read_text())
    assert run["run_metadata"]["jax_shuffle_decoder"] == "all_stages_v1"
    assert run["run_metadata"]["intensity_augmentation"]["label_vote"] == "shared_neighbors_v1"

    native = nnUNetPipeline(tmp_path)
    native.set_configuration("3d_fullres")
    native_model = native.load_model(checkpoint="final")
    assert not any(block.jax_shuffle_upsampling for block in native_model.decoder_blocks)
    test_image = rng.standard_normal((1, 8, 8, 8, 1), dtype=np.float32)
    np.testing.assert_array_equal(
        keras.ops.convert_to_numpy(native_model.predict_logits(test_image)),
        keras.ops.convert_to_numpy(pipe.load_model(checkpoint="final").predict_logits(test_image)),
    )
