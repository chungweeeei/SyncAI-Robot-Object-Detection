# Starts object_detector (syncai_object_detection) in the /<robot_id> namespace.
#
# Parameters, a later one winning key by key: params/object_detector_params.yaml,
# then params/models/<robot_model>.yaml (the robot's body; a model with no file
# is a refusal, nothing falls back), then the robot_id-prefixed frame.
#
# read_robot_id() / read_robot_model() are this package's own copies, as in the
# Workspace's launches: a launch file in one package does not import another's.
# use_sim_time is set only in the params YAML.

import configparser
import os

import launch
import launch_ros.actions
from launch import logging as launch_logging
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.substitutions import FindPackageShare

# Absolute, so it does not depend on the cwd.
DEFAULT_SYSTEM_INI = os.path.expanduser("~/robot_ws/config/system.ini")
FALLBACK_ROBOT_ID = "default_robot"
# Every INI before [system] robot_model existed is a G23's.
DEFAULT_ROBOT_MODEL = "g23"

logger = launch_logging.get_logger("object_detector.launch")


def read_robot_id(config_path: str) -> str:
    config = configparser.ConfigParser()
    if not config.read(config_path):
        logger.warning(
            f"System config '{config_path}' not found; "
            f"falling back to robot_id '{FALLBACK_ROBOT_ID}'"
        )
        return FALLBACK_ROBOT_ID

    robot_id = config.get("system", "robot_id", fallback="").strip()
    if not robot_id:
        logger.warning(
            f"No [system] robot_id in '{config_path}'; falling back to '{FALLBACK_ROBOT_ID}'"
        )
        return FALLBACK_ROBOT_ID

    return robot_id


def read_robot_model(config_path: str) -> str:
    """[system] robot_model of the INI, `g23` when the key (or the file) is missing."""
    config = configparser.ConfigParser()
    config.read(config_path)
    model = config.get("system", "robot_model", fallback="").strip().lower()
    if not model:
        logger.warning(
            f"No [system] robot_model in '{config_path}'; reading it as '{DEFAULT_ROBOT_MODEL}'"
        )
        return DEFAULT_ROBOT_MODEL
    return model


def model_params_file(pkg_share: str, model: str) -> str:
    """params/models/<model>.yaml in this package's share; raises when there is none."""
    path = os.path.join(pkg_share, "params", "models", f"{model}.yaml")
    if not os.path.isfile(path):
        raise RuntimeError(
            f"robot_model '{model}' has no params/models/{model}.yaml in "
            "syncai_object_detection; add one (see params/models/g23.yaml) and rebuild, or fix "
            "[system] robot_model"
        )
    logger.info(f"robot_model '{model}': {path}")
    return path


def launch_setup(context, *args, **kwargs):
    config_path = LaunchConfiguration("system_config").perform(context)
    robot_id = read_robot_id(config_path)

    pkg_share = FindPackageShare("syncai_object_detection").find("syncai_object_detection")
    params_file = os.path.join(pkg_share, "params", "object_detector_params.yaml")
    model_file = model_params_file(pkg_share, read_robot_model(config_path))

    # TF frame names are not namespaced by ROS. After the params files, so it wins.
    overrides = {"odom_frame": f"{robot_id}/pointlio_odom"}

    return [
        launch_ros.actions.Node(
            package="syncai_object_detection",
            executable="object_detector",
            namespace=robot_id,
            output="screen",
            parameters=[params_file, model_file, overrides],
        ),
    ]


def generate_launch_description():
    return launch.LaunchDescription(
        [
            DeclareLaunchArgument(
                "system_config",
                default_value=DEFAULT_SYSTEM_INI,
                description="Path to the system INI file providing [system] robot_id "
                "and robot_model",
            ),
            OpaqueFunction(function=launch_setup),
        ]
    )
