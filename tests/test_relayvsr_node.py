"""CPU-only proof of the upstream-model RelayVSR bridge contract."""


def _mock_torch(monkeypatch, relay, np):
    from contextlib import contextmanager

    class Torch:
        uint8 = np.uint8

        @staticmethod
        def from_numpy(value):
            return value

        @staticmethod
        @contextmanager
        def inference_mode():
            yield

    monkeypatch.setattr(
        relay.importlib,
        "import_module",
        lambda name: Torch if name == "torch" else None,
    )


def test_relay_schema_and_registration(memory):
    node = memory.NODE_CLASS_MAPPINGS["AWGMemoryRelayVSR"]
    assert node.INPUT_TYPES()["optional"]["allow_x4_downsample"] == (
        "BOOLEAN",
        {"default": False},
    )
    assert node.INPUT_TYPES()["optional"]["max_input_pixels"] == (
        "INT",
        {"default": 0, "min": 0, "step": 1},
    )
    assert node.INPUT_TYPES()["required"] == {
        "images": ("AWG_FRAMES",),
        "model": ("RELAYVSR_MODEL",),
    }
    assert node.RETURN_TYPES == ("AWG_FRAMES",)
    assert node.FUNCTION == "upscale"


def test_upstream_handle_streaming_restore_and_ownership(memory, tmp_path, monkeypatch):
    import importlib

    import numpy as np
    from bounded_test_support import make_store

    data = np.linspace(0, 1, 19 * 2 * 3 * 3, dtype=np.float32).reshape(19, 2, 3, 3)
    source, _ = make_store(memory, tmp_path, data)
    relay = importlib.import_module("saochep_bounded_under_test.relayvsr_node")
    monkeypatch.setattr(relay, "_interrupt", lambda: None)
    _mock_torch(monkeypatch, relay, np)
    calls = []

    class Engine:
        def restore(self, frames, **kwargs):
            calls.append(kwargs)
            for frame in frames:
                assert isinstance(frame, np.ndarray)
                yield np.repeat(np.repeat(frame.transpose(1, 2, 0), 4, 0), 4, 1)

    class Model:
        def ensure_loaded(self):
            calls.append("load")
            return Engine()

        def free(self):
            raise AssertionError("bridge must leave lifecycle to ComfyUI")

    result = memory.AWGMemoryRelayVSR().upscale(source, Model())[0]
    output = np.concatenate([result.read(0, 16), result.read(16, 3)])
    assert output.shape == (19, 8, 12, 3)
    assert output.dtype == np.float32
    np.testing.assert_allclose(output[:, 0, 0], np.rint(data[:, 0, 0] * 255) / 255)
    assert calls == [
        "load",
        {"seed": 42, "sr_ratio": 4, "chunk_len": 16, "check": relay._interrupt},
    ]
    assert not (source.output_root / source.prefix / source.directory_name).exists()


def test_bicubic_float_overshoot_is_clamped_at_uint8_boundary(
    memory, tmp_path, monkeypatch
):
    import importlib

    import numpy as np
    from bounded_test_support import make_store

    # Observed on the L4 reproduction after bicubic delivery resize:
    # finite float32 pixels ranged from -0.0337227 to 1.0344917.
    data = np.array(
        [[[[-0.0337227, 0.5, 1.0344917], [0.0, 1.0, 0.25]]]], dtype=np.float32
    )
    source, _ = make_store(memory, tmp_path, data)
    relay = importlib.import_module("saochep_bounded_under_test.relayvsr_node")
    _mock_torch(monkeypatch, relay, np)
    monkeypatch.setattr(relay, "_interrupt", lambda: None)

    frames = list(relay._input_frames(source))
    expected = np.array([[[0, 0]], [[128, 255]], [[255, 64]]], dtype=np.uint8)
    np.testing.assert_array_equal(frames[0], expected)
    np.testing.assert_array_equal(source.read(0, 1), data)


def test_nonfinite_and_nonimage_integer_inputs_remain_rejected(
    memory, tmp_path, monkeypatch
):
    import importlib

    import numpy as np
    import pytest
    from bounded_test_support import make_store

    relay = importlib.import_module("saochep_bounded_under_test.relayvsr_node")
    _mock_torch(monkeypatch, relay, np)
    monkeypatch.setattr(relay, "_interrupt", lambda: None)
    for bad in (np.nan, np.inf, -np.inf):
        source, _ = make_store(
            memory, tmp_path, np.full((1, 1, 1, 3), bad, dtype=np.float32)
        )
        with pytest.raises(memory.FrameStoreError, match="finite float RGB"):
            list(relay._input_frames(source))
    source, _ = make_store(memory, tmp_path, np.ones((1, 1, 1, 3), dtype=np.int16))
    with pytest.raises(memory.FrameStoreError, match="finite float RGB"):
        list(relay._input_frames(source))


def test_interrupt_closes_streams_writer_and_preserves_primary_error(
    memory, tmp_path, monkeypatch
):
    import importlib

    import numpy as np
    import pytest
    from bounded_test_support import make_store

    source, _ = make_store(memory, tmp_path, np.zeros((2, 2, 3, 3), dtype=np.uint8))
    relay = importlib.import_module("saochep_bounded_under_test.relayvsr_node")
    _mock_torch(monkeypatch, relay, np)
    state = {"checks": 0}

    def interrupt():
        state["checks"] += 1
        if state["checks"] == 5:
            raise InterruptedError("cancelled")

    monkeypatch.setattr(relay, "_interrupt", interrupt)
    closed = []

    class Engine:
        def restore(self, frames, **_kwargs):
            try:
                next(frames)
                yield np.zeros((8, 12, 3), dtype=np.uint8)
                next(frames)
            finally:
                closed.append("restore")
                raise RuntimeError("close failed")

    class Model:
        def ensure_loaded(self):
            return Engine()

    with pytest.raises(InterruptedError, match="cancelled"):
        memory.AWGMemoryRelayVSR().upscale(source, Model())
    assert "restore" in closed
    assert (source.output_root / source.prefix / source.directory_name).exists()
    partial = list((source.output_root / source.prefix).glob("frames-relayvsr-*"))
    assert len(partial) == 1


def test_invalid_output_shape_dtype_or_count_preserves_source(
    memory, tmp_path, monkeypatch
):
    import importlib

    import numpy as np
    import pytest
    from bounded_test_support import make_store

    relay = importlib.import_module("saochep_bounded_under_test.relayvsr_node")
    _mock_torch(monkeypatch, relay, np)
    monkeypatch.setattr(relay, "_interrupt", lambda: None)

    class Model:
        def __init__(self, output):
            self.output = output

        def ensure_loaded(self):
            return self

        def restore(self, frames, **_kwargs):
            next(frames)
            yield from self.output

    cases = [
        ([np.zeros((8, 11, 3), dtype=np.uint8)], "exact 4x"),
        ([np.zeros((8, 12, 3), dtype=np.float32)], "exact 4x"),
        ([], "frame count"),
    ]
    for output, error in cases:
        source, _ = make_store(memory, tmp_path, np.zeros((1, 2, 3, 3), dtype=np.uint8))
        with pytest.raises(memory.FrameStoreError, match=error):
            memory.AWGMemoryRelayVSR().upscale(source, Model(output))
        assert (source.output_root / source.prefix / source.directory_name).exists()


def test_native_x2_scale_and_default_x4_are_backward_compatible(
    memory, tmp_path, monkeypatch
):
    import importlib
    from types import SimpleNamespace

    import numpy as np
    from bounded_test_support import make_store

    relay = importlib.import_module("saochep_bounded_under_test.relayvsr_node")
    _mock_torch(monkeypatch, relay, np)
    monkeypatch.setattr(relay, "_interrupt", lambda: None)
    calls = []

    class Engine:
        geometry = SimpleNamespace(scale=2)

        def restore(self, frames, **kwargs):
            calls.append(kwargs)
            for frame in frames:
                yield np.repeat(np.repeat(frame.transpose(1, 2, 0), 2, 0), 2, 1)

    source, _ = make_store(memory, tmp_path, np.ones((3, 2, 3, 3), dtype=np.float32))
    result = relay.AWGMemoryRelayVSR().upscale(
        source, SimpleNamespace(ensure_loaded=lambda: Engine()), sr_ratio=2
    )[0]
    assert result.shape == (4, 6, 3)
    assert len(result) == 3
    assert calls[0]["sr_ratio"] == 2
    assert relay.AWGMemoryRelayVSR.INPUT_TYPES()["optional"]["sr_ratio"] == (
        "INT",
        {"default": 4, "min": 2, "max": 4, "step": 1},
    )


def test_x4_downsample_requires_opt_in_and_preserves_requested_ratio(
    memory, tmp_path, monkeypatch
):
    import importlib
    from types import SimpleNamespace

    import numpy as np
    import pytest
    from bounded_test_support import make_store

    relay = importlib.import_module("saochep_bounded_under_test.relayvsr_node")
    _mock_torch(monkeypatch, relay, np)
    monkeypatch.setattr(relay, "_interrupt", lambda: None)
    calls = []

    class Engine:
        geometry = SimpleNamespace(scale=4)

        def restore(self, frames, **kwargs):
            calls.append(kwargs)
            for frame in frames:
                yield np.repeat(np.repeat(frame.transpose(1, 2, 0), 2, 0), 2, 1)

    model = SimpleNamespace(ensure_loaded=lambda: Engine())
    source, _ = make_store(memory, tmp_path, np.ones((2, 2, 3, 3), dtype=np.uint8))
    with pytest.raises(memory.FrameStoreError, match="native X2"):
        relay.AWGMemoryRelayVSR().upscale(source, model, sr_ratio=2)
    assert (source.output_root / source.prefix / source.directory_name).exists()

    result = relay.AWGMemoryRelayVSR().upscale(
        source, model, sr_ratio=2, allow_x4_downsample=True
    )[0]
    assert result.shape == (4, 6, 3)
    assert len(result) == 2
    assert calls[0]["sr_ratio"] == 2


def test_x4_threefold_requires_explicit_opt_in_and_exact_geometry(
    memory, tmp_path, monkeypatch
):
    import importlib
    from types import SimpleNamespace

    import numpy as np
    import pytest
    from bounded_test_support import make_store

    relay = importlib.import_module("saochep_bounded_under_test.relayvsr_node")
    _mock_torch(monkeypatch, relay, np)
    monkeypatch.setattr(relay, "_interrupt", lambda: None)
    calls = []

    class Engine:
        geometry = SimpleNamespace(scale=4)

        def restore(self, frames, **kwargs):
            calls.append(kwargs)
            for frame in frames:
                yield np.repeat(np.repeat(frame.transpose(1, 2, 0), 3, 0), 3, 1)

    model = SimpleNamespace(ensure_loaded=lambda: Engine())
    node = relay.AWGMemoryRelayVSR()
    for geometry, allow in ((None, True), (2, True), (4, False)):
        engine = SimpleNamespace(geometry=SimpleNamespace(scale=geometry))
        source, _ = make_store(memory, tmp_path, np.ones((2, 2, 3, 3), dtype=np.uint8))
        with pytest.raises(memory.FrameStoreError, match="3x requires native X4"):
            node.upscale(source, SimpleNamespace(ensure_loaded=lambda e=engine: e),
                         sr_ratio=3, allow_x4_downsample=allow)
        assert (source.output_root / source.prefix / source.directory_name).exists()
    source, _ = make_store(memory, tmp_path, np.ones((2, 2, 3, 3), dtype=np.uint8))
    result = node.upscale(source, model, sr_ratio=3, allow_x4_downsample=True)[0]
    assert result.shape == (6, 9, 3)
    assert len(result) == 2
    assert calls[0]["sr_ratio"] == 3
    assert relay.AWGMemoryRelayVSR.INPUT_TYPES()["optional"]["sr_ratio"] == (
        "INT", {"default": 4, "min": 2, "max": 4, "step": 1}
    )


def test_unknown_native_geometry_is_rejected(memory, tmp_path, monkeypatch):
    import importlib
    from types import SimpleNamespace

    import numpy as np
    import pytest
    from bounded_test_support import make_store

    relay = importlib.import_module("saochep_bounded_under_test.relayvsr_node")
    _mock_torch(monkeypatch, relay, np)
    monkeypatch.setattr(relay, "_interrupt", lambda: None)
    for geometry in (None, SimpleNamespace(scale=3)):
        source, _ = make_store(memory, tmp_path, np.ones((1, 2, 3, 3), dtype=np.uint8))
        model = SimpleNamespace(
            ensure_loaded=lambda geometry=geometry: SimpleNamespace(geometry=geometry)
        )
        with pytest.raises(
            memory.FrameStoreError, match="native X2 checkpoints or opt-in"
        ):
            relay.AWGMemoryRelayVSR().upscale(
                source, model, sr_ratio=2, allow_x4_downsample=True
            )
        assert (source.output_root / source.prefix / source.directory_name).exists()


def test_over_budget_float64_inputs_are_bounded_before_float32_resize(
    memory, tmp_path, monkeypatch
):
    import importlib

    import numpy as np
    import torch
    from bounded_test_support import make_store

    relay = importlib.import_module("saochep_bounded_under_test.relayvsr_node")
    monkeypatch.setattr(
        relay.importlib, "import_module", lambda name: torch if name == "torch" else None
    )
    monkeypatch.setattr(relay, "_interrupt", lambda: None)
    frame = np.array(
        [[[-0.25, 0.2, 0.6], [0.8, 1.25, 0.4],
          [np.finfo(np.float64).max, -np.finfo(np.float64).max, 0.5]]],
        dtype=np.float64,
    )
    source, _ = make_store(memory, tmp_path, frame[None, ...])

    actual = list(relay._input_frames(source, target_shape=(2, 2)))[0].numpy()
    bounded = np.clip(frame, 0.0, 1.0)
    expected = torch.nn.functional.interpolate(
        torch.from_numpy(bounded.transpose(2, 0, 1).copy()).float().unsqueeze(0),
        size=(2, 2), mode="bicubic", align_corners=False, antialias=True,
    )[0].clamp(0, 1).mul(255).round().to(torch.uint8).numpy()
    np.testing.assert_array_equal(actual, expected)
    assert np.isfinite(actual).all()


def test_max_input_pixels_streams_antialiased_bicubic_before_quantization(
    memory, tmp_path, monkeypatch
):
    import importlib
    from types import SimpleNamespace

    import numpy as np
    import torch
    from bounded_test_support import make_store

    real_import_module = importlib.import_module
    relay = real_import_module("saochep_bounded_under_test.relayvsr_node")
    monkeypatch.setattr(
        relay.importlib,
        "import_module",
        lambda name: torch if name == "torch" else None,
    )
    monkeypatch.setattr(relay, "_interrupt", lambda: None)
    # Highly nonuniform RGB content makes accidental no-op/nearest resizing visible.
    frame = np.zeros((800, 1000, 3), dtype=np.float32)
    frame[100:350, 80:610, 0] = 0.83
    frame[::3, ::2, 1] = 0.61
    frame[500:, 400:, 2] = 1.0
    source, _ = make_store(memory, tmp_path, frame[None, ...])
    received = []

    class Engine:
        geometry = SimpleNamespace(scale=4)

        def restore(self, frames, **kwargs):
            for value in frames:
                received.append(value.numpy().copy())
                yield np.repeat(np.repeat(value.numpy().transpose(1, 2, 0), 3, 0), 3, 1)

    model = SimpleNamespace(ensure_loaded=lambda: Engine())
    result = relay.AWGMemoryRelayVSR().upscale(
        source, model, sr_ratio=3, allow_x4_downsample=True,
        max_input_pixels=409920,
    )[0]
    expected_shape = relay._input_shape(800, 1000, 409920)
    assert expected_shape == (572, 714)
    assert expected_shape[0] * expected_shape[1] <= 409920
    assert received[0].shape == (3, *expected_shape)
    expected_pixels = torch.nn.functional.interpolate(
        torch.from_numpy(frame.transpose(2, 0, 1).copy()).unsqueeze(0),
        size=expected_shape,
        mode="bicubic",
        align_corners=False,
        antialias=True,
    )[0]
    expected_pixels = np.rint(
        expected_pixels.clamp(0, 1).mul(255).numpy()
    ).astype(np.uint8)
    np.testing.assert_array_equal(received[0], expected_pixels)
    assert result.shape == (expected_shape[0] * 3, expected_shape[1] * 3, 3)


def test_max_input_pixels_noop_geometry_and_invalid_values(
    memory, tmp_path, monkeypatch
):
    import importlib
    from types import SimpleNamespace

    import numpy as np
    import pytest
    from bounded_test_support import make_store

    relay = importlib.import_module("saochep_bounded_under_test.relayvsr_node")
    _mock_torch(monkeypatch, relay, np)
    monkeypatch.setattr(relay, "_interrupt", lambda: None)
    assert relay._input_shape(640, 640, 409920) == (640, 640)
    assert relay._input_shape(320, 1280, 409920) == (320, 1280)
    assert relay._input_shape(480, 854, 0) == (480, 854)
    assert relay._input_shape(1000, 1000, 409920) == (640, 640)

    class Engine:
        geometry = SimpleNamespace(scale=4)

        def restore(self, frames, **_kwargs):
            for value in frames:
                yield np.repeat(np.repeat(value.transpose(1, 2, 0), 4, 0), 4, 1)

    node = relay.AWGMemoryRelayVSR()
    model = SimpleNamespace(ensure_loaded=lambda: Engine())
    for invalid in (-1, True, 1.5, "10"):
        source, _ = make_store(
            memory, tmp_path, np.zeros((1, 4, 4, 3), dtype=np.uint8)
        )
        with pytest.raises(memory.FrameStoreError, match="nonnegative integer"):
            node.upscale(source, model, max_input_pixels=invalid)
    source, _ = make_store(
        memory, tmp_path, np.zeros((1, 4, 4, 3), dtype=np.uint8)
    )
    with pytest.raises(memory.FrameStoreError, match="too small"):
        node.upscale(source, model, max_input_pixels=1)


def test_x2_route_refuses_x4_checkpoints_and_invalid_scales(
    memory, tmp_path, monkeypatch
):
    import importlib
    from types import SimpleNamespace

    import numpy as np
    import pytest
    from bounded_test_support import make_store

    relay = importlib.import_module("saochep_bounded_under_test.relayvsr_node")
    _mock_torch(monkeypatch, relay, np)
    monkeypatch.setattr(relay, "_interrupt", lambda: None)
    engine = SimpleNamespace(geometry=SimpleNamespace(scale=4))
    model = SimpleNamespace(ensure_loaded=lambda: engine)
    source, _ = make_store(memory, tmp_path, np.ones((1, 2, 3, 3), dtype=np.uint8))
    for scale in (True, 0, 1, 5, 8):
        with pytest.raises(memory.FrameStoreError, match="scale must be"):
            relay.AWGMemoryRelayVSR().upscale(source, model, sr_ratio=scale)
    with pytest.raises(memory.FrameStoreError, match="native X2 checkpoints"):
        relay.AWGMemoryRelayVSR().upscale(source, model, sr_ratio=2)
    assert len(source.read(0, 1)) == 1
