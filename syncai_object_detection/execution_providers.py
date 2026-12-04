"""
The provider list onnxruntime is handed for one session. No onnxruntime and
no ROS in here, so the rules are tested anywhere.

Only TensorRT takes options: it compiles each network into an engine for a
range of input shapes, and an input outside the range it was built for makes
it build another, which takes seconds to minutes. Every other provider is
passed by name.
"""

from dataclasses import dataclass

TENSORRT = "TensorrtExecutionProvider"


@dataclass(frozen=True)
class TensorrtSettings:
    """How TensorRT builds its engines; the same for every session of a node."""

    fp16: bool
    # Absolute: engines and the timing cache are kept here between starts.
    cache_dir: str
    workspace_bytes: int


@dataclass(frozen=True)
class ShapeRange:
    """One network input's smallest, most common and largest shape."""

    input_name: str
    min: tuple
    opt: tuple
    max: tuple


def session_providers(names, tensorrt, shape_range):
    """names in onnxruntime's form, in their order; TensorRT's paired with its options."""
    providers = []
    for name in names:
        if name != TENSORRT:
            providers.append(name)
            continue
        if tensorrt is None:
            raise ValueError(f"{TENSORRT} is listed, but no TensorrtSettings were given")
        providers.append((name, tensorrt_options(tensorrt, shape_range)))
    return providers


def tensorrt_options(settings, shape_range):
    """TensorRT's provider options for one session, its profile set to shape_range."""

    def profile(shape):
        return f"{shape_range.input_name}:{'x'.join(str(d) for d in shape)}"

    return {
        "trt_fp16_enable": settings.fp16,
        "trt_max_workspace_size": settings.workspace_bytes,
        # Both caches, or every start builds the engines again.
        "trt_engine_cache_enable": True,
        "trt_engine_cache_path": settings.cache_dir,
        "trt_timing_cache_enable": True,
        "trt_timing_cache_path": settings.cache_dir,
        "trt_profile_min_shapes": profile(shape_range.min),
        "trt_profile_opt_shapes": profile(shape_range.opt),
        "trt_profile_max_shapes": profile(shape_range.max),
    }
