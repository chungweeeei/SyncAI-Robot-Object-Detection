import os
from glob import glob

from setuptools import find_packages, setup

package_name = "syncai_object_detection"

setup(
    name=package_name,
    version="0.0.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        (os.path.join("share", package_name, "launch"), glob("launch/*.launch.py")),
        (os.path.join("share", package_name, "params"), glob("params/*.yaml")),
        (os.path.join("share", package_name, "params", "models"), glob("params/models/*.yaml")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="andy_tseng",
    maintainer_email="chungweeeei@gmail.com",
    description="3D boxes of people and vehicles from the robot's LiDAR (CenterPoint, ONNX)",
    license="Apache-2.0",
    extras_require={"test": ["pytest"]},
    entry_points={
        "console_scripts": [
            "object_detector = syncai_object_detection.object_detector_node:main",
        ],
    },
)
