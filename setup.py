import os
from glob import glob
from setuptools import setup

package_name = "vlm_pilot"

setup(
    name=package_name,
    version="0.1.0",
    packages=[package_name],
    data_files=[
        ("share/ament_index/resource_index/packages",
            ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        (os.path.join("share", package_name, "launch"), glob("launch/*.launch.py")),
        (os.path.join("share", package_name, "config"), glob("config/*.yaml")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="siming",
    maintainer_email="a-grishin@brexa.com",
    description="End-to-end VLM pilot: camera -> PC (Ollama Qwen2.5-VL) -> /cmd_vel",
    license="MIT",
    entry_points={
        "console_scripts": [
            "pilot_node = vlm_pilot.pilot_node:main",
        ],
    },
)
