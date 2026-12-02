"""Bounded bridge to the upstream ComfyUI RelayVSR model loader."""

from __future__ import annotations

import importlib
import math
import sys
import threading
from typing import Any, Iterator

import numpy as np

from .frame_store import FrameStore, FrameStoreError, FrameStoreWriter

_RESTORE_LOCK = threading.Lock()


def _interrupt() -> None:
    importlib.import_module(
        "comfy.model_management"
    ).throw_exception_if_processing_interrupted()


def _input_shape(height: int, width: int, budget: int) -> tuple[int, int]:
    if not budget or width * height <= budget:
        return height, width
    resized = tuple(
        2 * (math.isqrt((axis * axis * budget) // (width * height)) // 2)
        for axis in (height, width)
    )
    if min(resized) == 0:
        raise FrameStoreError("max_input_pixels is too small for aligned RelayVSR input.")
    return resized


def _input_frames(images: FrameStore, target_shape: tuple[int, int] | None = None) -> Iterator[Any]:
    torch = importlib.import_module("torch")
    for batch in images.iter_batches(check=_interrupt):
        try:
            for frame in batch:
                _interrupt()
                if frame.shape != images.shape or frame.shape[2] != 3:
                    raise FrameStoreError("RelayVSR accepts RGB frames only.")
                if frame.dtype == np.uint8:
                    rgb = frame
                elif frame.dtype.kind == "f" and np.isfinite(frame).all():
                    # Keep the existing conversion for frames that do not need
                    # resizing. Resized float inputs are clipped in their source
                    # dtype before narrowing to the model's float32 domain.
                    rgb = np.rint(frame.clip(0, 1) * 255).astype(np.uint8)
                else:
                    raise FrameStoreError("Frames must be uint8 or finite float RGB.")
                if target_shape is not None and target_shape != images.shape[:2]:
                    source_pixels = frame
                    if frame.dtype.kind == "f":
                        source_pixels = frame.clip(0, 1)
                    pixels = torch.from_numpy(
                        np.ascontiguousarray(source_pixels.transpose(2, 0, 1))
                    ).to(dtype=torch.float32)
                    if frame.dtype == np.uint8:
                        pixels = pixels / 255.0
                    if not torch.isfinite(pixels).all():
                        raise FrameStoreError("Resized model inputs must remain finite.")
                    pixels = torch.nn.functional.interpolate(
                        pixels.unsqueeze(0),
                        size=target_shape,
                        mode="bicubic",
                        align_corners=False,
                        antialias=True,
                    )[0]
                    if not torch.isfinite(pixels).all():
                        raise FrameStoreError("Resized model inputs must remain finite.")
                    rgb = np.rint(
                        pixels.clamp(0, 1).mul(255).cpu().numpy().transpose(1, 2, 0)
                    ).astype(np.uint8)
                    del pixels
                yield torch.from_numpy(np.ascontiguousarray(rgb.transpose(2, 0, 1)))
        finally:
            del batch


class AWGMemoryRelayVSR:
    CATEGORY = "AIWorkerGrid/Memory"
    RETURN_TYPES = ("AWG_FRAMES",)
    FUNCTION = "upscale"

    @classmethod
    def IS_CHANGED(cls, **_kwargs: Any) -> float:
        return float("nan")

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        return {
            "required": {
                "images": ("AWG_FRAMES",),
                "model": ("RELAYVSR_MODEL",),
            },
            "optional": {
                "sr_ratio": ("INT", {"default": 4, "min": 2, "max": 4, "step": 1}),
                "allow_x4_downsample": ("BOOLEAN", {"default": False}),
                "max_input_pixels": ("INT", {"default": 0, "min": 0, "step": 1}),
            },
        }

    def upscale(
        self,
        images: FrameStore,
        model: Any,
        sr_ratio: int = 4,
        allow_x4_downsample: bool = False,
        max_input_pixels: int = 0,
    ) -> tuple[FrameStore]:
        if not isinstance(images, FrameStore):
            raise FrameStoreError("RelayVSR requires an AWG frame-store handle.")
        if not callable(getattr(model, "ensure_loaded", None)):
            raise FrameStoreError("Connect the upstream RelayVSR model loader.")
        if type(sr_ratio) is not int or sr_ratio not in (2, 3, 4):
            raise FrameStoreError("RelayVSR scale must be 2, 3, or 4.")
        if type(max_input_pixels) is not int or max_input_pixels < 0:
            raise FrameStoreError("max_input_pixels must be a nonnegative integer.")
        input_height, input_width = _input_shape(
            images.shape[0], images.shape[1], max_input_pixels
        )
        output_shape = (
            input_height * sr_ratio,
            input_width * sr_ratio,
            3,
        )
        writer = FrameStoreWriter(
            images.output_root, images.prefix, "relayvsr", images.fps
        )
        restore = iterator = None
        with _RESTORE_LOCK:
            try:
                _interrupt()
                torch = importlib.import_module("torch")
                with torch.inference_mode():
                    engine = model.ensure_loaded()
                    native_scale = getattr(
                        getattr(engine, "geometry", None), "scale", None
                    )
                    if sr_ratio == 2 and not (
                        native_scale == 2
                        or (native_scale == 4 and allow_x4_downsample is True)
                    ):
                        raise FrameStoreError(
                            "RelayVSR 2x requires native X2 checkpoints or opt-in with native X4 checkpoints."
                        )
                    if sr_ratio == 3 and not (
                        native_scale == 4 and allow_x4_downsample is True
                    ):
                        raise FrameStoreError(
                            "RelayVSR 3x requires native X4 checkpoints and explicit opt-in."
                        )
                    _interrupt()
                    target_shape = (input_height, input_width)
                    iterator = _input_frames(
                        images,
                        target_shape if target_shape != images.shape[:2] else None,
                    )
                    restore = engine.restore(
                        iterator,
                        seed=42,
                        sr_ratio=sr_ratio,
                        chunk_len=16,
                        check=_interrupt,
                    )
                    expected = 0
                    for output in restore:
                        _interrupt()
                        array = np.asarray(output)
                        if array.dtype != np.uint8 or array.shape != output_shape:
                            raise FrameStoreError(
                                f"RelayVSR output must be exact {sr_ratio}x HWC uint8 RGB."
                            )
                        if np.dtype(images.dtype).kind == "f":
                            array = array.astype(np.float32) / 255.0
                            array = array.astype(np.dtype(images.dtype), copy=False)
                        writer.append(array[None, ...], check=_interrupt)
                        expected += 1
                _interrupt()
                if expected != len(images):
                    raise FrameStoreError(
                        "RelayVSR output frame count does not match input."
                    )
                result = writer.finish()
            finally:
                primary_error = sys.exc_info()[0] is not None
                cleanup_errors = []
                for stream in (restore, iterator):
                    try:
                        close = getattr(stream, "close", None)
                        if close is not None:
                            close()
                    except BaseException as exc:
                        cleanup_errors.append(exc)
                try:
                    writer.close()
                except BaseException as exc:
                    cleanup_errors.append(exc)
                if cleanup_errors and not primary_error:
                    raise cleanup_errors[0]
        images.discard()
        return (result,)
