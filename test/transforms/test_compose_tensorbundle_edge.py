import keras
import numpy as np
import pytest
from keras import ops

from medicai.transforms import (
    Compose,
    Flip,
    RandomChoice,
    RandomShiftIntensity,
    ScaleIntensityRange,
    ShiftIntensity,
    TensorBundle,
)


def as_numpy(tensor, dtype=None):
    return np.asarray(ops.convert_to_numpy(tensor), dtype=dtype)


@pytest.mark.unit
def test_compose_converts_numpy_for_data_and_meta():
    image = np.ones((4, 4, 1), dtype=np.float32)
    label = np.zeros((4, 4, 1), dtype=np.int32)
    meta = {"affine": np.eye(4, dtype=np.float32)}

    pipeline = Compose([])
    output = pipeline({"image": image, "label": label}, meta)

    assert isinstance(output, TensorBundle)
    assert hasattr(output["image"], "shape")
    assert hasattr(output["label"], "shape")
    assert hasattr(output["affine"], "shape")


@pytest.mark.unit
def test_compose_applies_transforms_in_order():
    def add_one(bundle):
        bundle["image"] = bundle["image"] + 1.0
        return bundle

    def multiply_by_two(bundle):
        bundle["image"] = bundle["image"] * 2.0
        return bundle

    pipeline = Compose([add_one, multiply_by_two])
    output = pipeline({"image": ops.convert_to_tensor(np.array([[[1.0]]], dtype=np.float32))})

    # (1 + 1) * 2 = 4
    assert float(as_numpy(output["image"]).item()) == 4.0


@pytest.mark.unit
def test_tensorbundle_repr_contains_data_and_meta():
    bundle = TensorBundle({"image": ops.zeros((2, 2, 1), dtype="float32")}, {"spacing": [1.0, 1.0]})
    value = repr(bundle)
    assert "TensorBundle" in value
    assert "spacing" in value


@pytest.mark.unit
def test_compose_inverse_reverses_invertible_transforms_only():
    image = ops.convert_to_tensor(np.arange(6, dtype=np.float32).reshape(2, 3, 1))
    pipeline = Compose(
        [
            Flip(keys=["image"], spatial_axis=1, input_layout="HWC"),
            ShiftIntensity(keys=["image"], offset=3.0, input_layout="HWC"),
        ]
    )

    forward = pipeline({"image": image})
    restored = pipeline.inverse(forward)

    expected = as_numpy(image)
    np.testing.assert_allclose(as_numpy(restored["image"]), expected)


@pytest.mark.unit
def test_compose_inverse_accepts_tensorbundle_input():
    image = np.arange(6, dtype=np.float32).reshape(2, 3, 1)
    pipeline = Compose([Flip(keys=["image"], spatial_axis=1, input_layout="HWC")])

    forward = pipeline({"image": image})
    restored = pipeline.inverse(TensorBundle({"image": forward["image"]}, forward.meta))

    np.testing.assert_allclose(as_numpy(restored["image"]), image)


@pytest.mark.unit
def test_compose_inverse_traverses_nested_compose_blocks():
    image = ops.convert_to_tensor(np.arange(6, dtype=np.float32).reshape(2, 3, 1))
    inner = Compose([Flip(keys=["image"], spatial_axis=1, input_layout="HWC")])
    outer = Compose([inner, ShiftIntensity(keys=["image"], offset=3.0, input_layout="HWC")])

    forward = outer({"image": image})
    restored = outer.inverse(forward)

    expected = as_numpy(image)
    np.testing.assert_allclose(as_numpy(restored["image"]), expected)


@pytest.mark.unit
def test_compose_inverse_handles_repeated_shift_intensity_instances():
    image = ops.convert_to_tensor(np.arange(6, dtype=np.float32).reshape(2, 3, 1))
    pipeline = Compose(
        [
            ShiftIntensity(keys=["image"], offset=2.0, input_layout="HWC"),
            ShiftIntensity(keys=["image"], offset=-0.5, input_layout="HWC"),
        ]
    )

    forward = pipeline({"image": image})
    restored = pipeline.inverse(TensorBundle({"image": forward["image"]}, forward.meta))

    np.testing.assert_allclose(
        as_numpy(restored["image"]),
        as_numpy(image),
        rtol=1e-6,
    )
    assert restored.get_applied_transforms() == []


@pytest.mark.unit
def test_compose_inverse_handles_repeated_scale_intensity_range_instances():
    image = ops.convert_to_tensor(np.array([[[0.0], [0.5], [1.0]]], dtype=np.float32))
    pipeline = Compose(
        [
            ScaleIntensityRange(
                keys=["image"],
                source_value_range=(0.0, 1.0),
                target_value_range=(-1.0, 1.0),
                input_layout="HWC",
            ),
            ScaleIntensityRange(
                keys=["image"],
                source_value_range=(-1.0, 1.0),
                target_value_range=(0.0, 255.0),
                input_layout="HWC",
            ),
        ]
    )

    forward = pipeline({"image": image})
    restored = pipeline.inverse(TensorBundle({"image": forward["image"]}, forward.meta))

    np.testing.assert_allclose(
        as_numpy(restored["image"]),
        as_numpy(image),
        rtol=1e-6,
    )
    assert restored.get_applied_transforms() == []


@pytest.mark.unit
def test_compose_inverse_handles_repeated_random_shift_intensity_instances():
    image = ops.convert_to_tensor(np.arange(6, dtype=np.float32).reshape(2, 3, 1))
    pipeline = Compose(
        [
            RandomShiftIntensity(keys=["image"], offset=0.25, prob=1.0, input_layout="HWC"),
            RandomShiftIntensity(keys=["image"], offset=0.5, prob=1.0, input_layout="HWC"),
        ]
    )

    forward = pipeline({"image": image})
    restored = pipeline.inverse(TensorBundle({"image": forward["image"]}, forward.meta))

    np.testing.assert_allclose(
        as_numpy(restored["image"]),
        as_numpy(image),
        rtol=1e-6,
    )
    assert forward.get_applied_transforms() == []


@pytest.mark.unit
def test_random_choice_applies_exact_number_without_replacement():
    class AppendTag:
        def __init__(self, tag):
            self.tag = tag

        def __call__(self, bundle):
            bundle.meta.setdefault("order", []).append(self.tag)
            bundle["image"] = bundle["image"] + 1.0
            return bundle

    transform = RandomChoice(
        transforms=[AppendTag("a"), AppendTag("b"), AppendTag("c")],
        num_choices=2,
        prob=1.0,
    )
    image = ops.convert_to_tensor(np.zeros((2, 2, 1), dtype=np.float32))

    forward = transform({"image": image})
    trace = forward.get_applied_transforms()[-1]

    assert float(as_numpy(forward["image"])[0, 0, 0]) == 2.0
    assert len(trace["params"]["selected_indices"]) == 2
    assert len(set(trace["params"]["selected_indices"])) == 2
    assert len(forward.meta["order"]) == 2
    assert trace["params"]["num_selected"] == 2


@pytest.mark.unit
def test_random_choice_respects_prob_zero():
    transform = RandomChoice(
        transforms=[ShiftIntensity(keys=["image"], offset=2.0, input_layout="HWC")],
        num_choices=1,
        prob=0.0,
    )
    image = ops.convert_to_tensor(np.ones((2, 2, 1), dtype=np.float32))

    forward = transform({"image": image})
    trace = forward.get_applied_transforms()[-1]

    np.testing.assert_allclose(as_numpy(forward["image"]), 1.0)
    assert trace["applied"] is False
    assert trace["params"]["selected_indices"] == []


@pytest.mark.unit
def test_random_choice_weights_can_force_selection():
    transform = RandomChoice(
        transforms=[
            ShiftIntensity(keys=["image"], offset=5.0, input_layout="HWC"),
            ShiftIntensity(keys=["image"], offset=100.0, input_layout="HWC"),
        ],
        num_choices=1,
        prob=1.0,
        weights=[1.0, 0.0],
    )
    image = ops.convert_to_tensor(np.ones((2, 2, 1), dtype=np.float32))

    forward = transform({"image": image})
    trace = forward.get_applied_transforms()[-1]

    np.testing.assert_allclose(as_numpy(forward["image"]), 6.0)
    assert trace["params"]["selected_indices"] == [0]


@pytest.mark.unit
@pytest.mark.skipif(keras.config.backend() != "jax", reason="Tests JAX compiled branch state.")
@pytest.mark.parametrize("prob", [1.0, 0.0], ids=["applied", "skipped"])
def test_compiled_random_choice_advances_only_selected_child_generators(prob):
    children = [
        RandomShiftIntensity(keys=["image"], offset=1.0, prob=1.0, input_layout="HWC", seed=seed)
        for seed in (11, 12, 13)
    ]
    nested_choice = RandomChoice([children[0]], seed=17)
    choice = RandomChoice(
        [nested_choice, children[1], children[2]],
        num_choices=2,
        prob=prob,
        weights=[1.0, 1.0, 0.0],
        seed=19,
    )
    pipeline = Compose([choice], jit_compile=True)
    sample = {"image": ops.zeros((4, 4, 1), dtype="float32")}

    def child_states():
        return [as_numpy(child.seed_generator.state.value).copy() for child in children]

    before = child_states()
    first = as_numpy(pipeline(sample)["image"])
    after_first = child_states()
    second = as_numpy(pipeline(sample)["image"])
    after_second = child_states()

    for previous, current in ((before, after_first), (after_first, after_second)):
        advanced = [not np.array_equal(a, b) for a, b in zip(previous, current, strict=True)]
        assert advanced == [bool(prob), bool(prob), False]
    if prob:
        assert not np.array_equal(first, second)
    else:
        np.testing.assert_array_equal(first, as_numpy(sample["image"]))
        np.testing.assert_array_equal(second, first)


@pytest.mark.unit
def test_compose_rejects_non_boolean_jit_compile_flag():
    with pytest.raises(TypeError, match="jit_compile.*boolean"):
        Compose([], jit_compile="auto")


@pytest.mark.unit
@pytest.mark.skipif(keras.config.backend() != "jax", reason="Tests JAX CPU compilation.")
@pytest.mark.parametrize("num_transforms, expected_barriers", [(0, 0), (1, 0), (3, 2)])
def test_compose_jax_cpu_compiles_barriers_between_transforms(num_transforms, expected_barriers):
    import jax

    pipeline = Compose(
        [
            ShiftIntensity(keys=["image"], offset=1.0, input_layout="HWC")
            for _ in range(num_transforms)
        ],
        jit_compile=True,
    )

    with jax.default_device(jax.devices("cpu")[0]):
        sample = {
            "image": ops.zeros((4, 4, 1), dtype="float32"),
            "label": ops.ones((4, 4, 1), dtype="int32"),
        }
        compiled = pipeline._get_compiled_forward()
        hlo = compiled.lower(sample).as_text()
        assert hlo.count("stablehlo.optimization_barrier") == expected_barriers
        output = pipeline(sample)

    np.testing.assert_allclose(as_numpy(output["image"]), num_transforms)
    np.testing.assert_array_equal(as_numpy(output["label"]), as_numpy(sample["label"]))


@pytest.mark.unit
@pytest.mark.skipif(keras.config.backend() != "jax", reason="Tests JAX compiled Compose dispatch.")
def test_compose_jax_jit_honors_apply_override():
    class ScaledCompose(Compose):
        def apply(self, bundle: TensorBundle) -> TensorBundle:
            result = super().apply(bundle)
            result["image"] = result["image"] * 3.0
            return result

    transforms = [ShiftIntensity(keys=["image"], offset=2.0, input_layout="HWC")]
    sample = {"image": ops.zeros((4, 4, 1), dtype="float32")}

    eager = ScaledCompose(transforms)(sample)
    compiled = ScaledCompose(transforms, jit_compile=True)(sample)

    np.testing.assert_allclose(as_numpy(eager["image"]), 6.0)
    np.testing.assert_array_equal(as_numpy(compiled["image"]), as_numpy(eager["image"]))


@pytest.mark.unit
def test_compose_jit_compile_accepts_new_spatial_shape():
    pipeline = Compose(
        [ShiftIntensity(keys=["image"], offset=2.0, input_layout="HWC")],
        jit_compile=True,
    )

    first = pipeline.warmup({"image": ops.ones((4, 4, 1), dtype="float32")})
    second = pipeline({"image": ops.ones((5, 6, 1), dtype="float32")})

    assert tuple(first["image"].shape) == (4, 4, 1)
    assert tuple(second["image"].shape) == (5, 6, 1)
    np.testing.assert_allclose(as_numpy(first["image"]), 3.0)
    np.testing.assert_allclose(as_numpy(second["image"]), 3.0)


@pytest.mark.unit
def test_compose_jit_compile_clears_cache_after_failure():
    def fail(_bundle):
        raise RuntimeError("intentional compiled pipeline failure")

    pipeline = Compose([fail], jit_compile=True)

    with pytest.raises(RuntimeError, match="intentional compiled pipeline failure"):
        pipeline({"image": ops.ones((4, 4, 1), dtype="float32")})

    assert pipeline._compiled_forward is None


@pytest.mark.unit
def test_compose_jit_compile_preserves_multiple_data_keys():
    pipeline = Compose(
        [
            ShiftIntensity(
                keys=["image", "label"],
                offset=2.0,
                input_layout="HWC",
            )
        ],
        jit_compile=True,
    )
    output = pipeline(
        {
            "image": ops.ones((4, 4, 1), dtype="float32"),
            "label": ops.zeros((4, 4, 1), dtype="float32"),
        }
    )

    np.testing.assert_allclose(as_numpy(output["image"]), 3.0)
    np.testing.assert_allclose(as_numpy(output["label"]), 2.0)
    assert tuple(output["image"].shape) == (4, 4, 1)
    assert tuple(output["label"].shape) == (4, 4, 1)


@pytest.mark.unit
def test_compose_jit_compile_uses_persistent_random_generator():
    def make_pipeline(seed):
        return Compose(
            [
                RandomShiftIntensity(
                    keys=["image"],
                    offset=1.0,
                    prob=1.0,
                    input_layout="HWC",
                    seed=seed,
                )
            ],
            jit_compile=True,
        )

    sample = {"image": ops.zeros((4, 4, 1), dtype="float32")}
    samples = [sample, sample]
    if keras.config.backend() == "jax":
        samples.append({"image": ops.zeros((5, 6, 1), dtype="float32")})

    pipeline = make_pipeline(11)
    replay = make_pipeline(keras.random.SeedGenerator(11))
    warmup = as_numpy(pipeline.warmup(sample)["image"])
    np.testing.assert_array_equal(warmup, as_numpy(replay.warmup(sample)["image"]))

    previous = warmup
    for inputs in samples:
        draw = as_numpy(pipeline(inputs)["image"])
        replay_draw = as_numpy(replay(inputs)["image"])
        assert draw.item(0) != previous.item(0)
        np.testing.assert_array_equal(draw, replay_draw)
        previous = draw


@pytest.mark.unit
def test_compose_jit_compile_inverse_is_not_supported():
    pipeline = Compose([], jit_compile=True)

    assert pipeline.invertible is False
    with pytest.raises(ValueError, match="cannot be inverted.*transform traces"):
        pipeline.inverse({"image": ops.ones((4, 4, 1), dtype="float32")})


@pytest.mark.unit
def test_compose_warmup_requires_jit_compile():
    pipeline = Compose([])

    with pytest.raises(ValueError, match="warmup.*jit_compile=True"):
        pipeline.warmup({"image": ops.ones((4, 4, 1), dtype="float32")})


@pytest.mark.unit
def test_compose_jit_compile_runs_and_caches():
    image = ops.ones((4, 4, 1), dtype="float32")
    pipeline = Compose(
        [ShiftIntensity(keys=["image"], offset=2.0, input_layout="HWC")],
        jit_compile=True,
    )

    output = pipeline.warmup({"image": image})

    np.testing.assert_allclose(as_numpy(output["image"]), 3.0)
    compiled_forward = pipeline._compiled_forward
    assert compiled_forward is not None

    second = pipeline({"image": image})
    assert pipeline._compiled_forward is compiled_forward
    np.testing.assert_allclose(as_numpy(second["image"]), 3.0)


@pytest.mark.unit
def test_compose_jit_compile_rejects_metadata():
    image = ops.ones((4, 4, 1), dtype="float32")
    pipeline = Compose([], jit_compile=True)

    with pytest.raises(ValueError, match="requires empty metadata"):
        pipeline({"image": image}, {"affine": ops.eye(4)})
