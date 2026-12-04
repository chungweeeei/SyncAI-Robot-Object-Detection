"""The provider list onnxruntime is handed per session. No onnxruntime, no ROS."""

import pytest

from syncai_object_detection import execution_providers as ep

SETTINGS = ep.TensorrtSettings(fp16=True, cache_dir="/cache", workspace_bytes=4 << 30)
ENCODER = ep.ShapeRange("input_features", (1, 32, 9), (6000, 32, 9), (40000, 32, 9))


def test_other_providers_pass_through_in_order():
    names = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    assert ep.session_providers(names, None, ENCODER) == names


def test_tensorrt_gets_its_options_and_keeps_its_place():
    names = ["CUDAExecutionProvider", ep.TENSORRT, "CPUExecutionProvider"]
    providers = ep.session_providers(names, SETTINGS, ENCODER)
    assert providers[0] == "CUDAExecutionProvider"
    assert providers[2] == "CPUExecutionProvider"
    name, options = providers[1]
    assert name == ep.TENSORRT
    assert options == {
        "trt_fp16_enable": True,
        "trt_max_workspace_size": 4 << 30,
        "trt_engine_cache_enable": True,
        "trt_engine_cache_path": "/cache",
        "trt_timing_cache_enable": True,
        "trt_timing_cache_path": "/cache",
        "trt_profile_min_shapes": "input_features:1x32x9",
        "trt_profile_opt_shapes": "input_features:6000x32x9",
        "trt_profile_max_shapes": "input_features:40000x32x9",
    }


def test_fp16_off_is_passed_on():
    settings = ep.TensorrtSettings(fp16=False, cache_dir="/cache", workspace_bytes=1 << 30)
    _, options = ep.session_providers([ep.TENSORRT], settings, ENCODER)[0]
    assert options["trt_fp16_enable"] is False
    assert options["trt_max_workspace_size"] == 1 << 30


def test_tensorrt_without_settings_is_refused():
    with pytest.raises(ValueError, match="TensorrtExecutionProvider"):
        ep.session_providers([ep.TENSORRT, "CPUExecutionProvider"], None, ENCODER)


def test_a_fixed_shape_is_one_shape_three_times():
    shape = (1, 32, 480, 480)
    head = ep.ShapeRange("spatial_features", shape, shape, shape)
    _, options = ep.session_providers([ep.TENSORRT], SETTINGS, head)[0]
    for key in ("trt_profile_min_shapes", "trt_profile_opt_shapes", "trt_profile_max_shapes"):
        assert options[key] == "spatial_features:1x32x480x480"
