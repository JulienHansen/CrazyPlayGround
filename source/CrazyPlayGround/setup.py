# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Installation script for the 'CrazyPlayGround' python package."""

import os
import toml

from setuptools import setup

# Obtain the extension data from the extension.toml file
EXTENSION_PATH = os.path.dirname(os.path.realpath(__file__))
# Read the extension.toml file
EXTENSION_TOML_DATA = toml.load(os.path.join(EXTENSION_PATH, "config", "extension.toml"))

# Minimum dependencies required prior to installation
INSTALL_REQUIRES = [
    # NOTE: Add dependencies
    "psutil",
    "pyyaml",
    "toml",
]

EXTRAS_REQUIRE = {
    "rl":["skrl>=2.1.0", "rsl-rl-lib>=5.2.0", "stable-baselines3>=2.8.0", "rl-games>=1.6.1", "wandb>=0.26.1", "pyarrow>=14.0",
          "onnx>=1.17", "onnxscript>=0.2"],  # policy export to ONNX (scripts/export/onnx_policy.py)
    # skrl: only multi_drones_exec/ still loads skrl checkpoints; single_drone_exec/ flies ONNX
    "deploy":["cflib>=0.1.32", "pyarrow>=14.0", "skrl>=2.1.0", "matplotlib", "onnxruntime>=1.20"],
    "teleop":["pygame>=2.6"],
    "docs":["mkdocs-material>=9.5"],
}

EXTRAS_REQUIRE["all"] = sum(EXTRAS_REQUIRE.values(), [])

# Installation operation
setup(
    name="CrazyPlayGround",
    packages=["CrazyPlayGround"],
    author=EXTENSION_TOML_DATA["package"]["author"],
    maintainer=EXTENSION_TOML_DATA["package"]["maintainer"],
    url=EXTENSION_TOML_DATA["package"]["repository"],
    version=EXTENSION_TOML_DATA["package"]["version"],
    description=EXTENSION_TOML_DATA["package"]["description"],
    keywords=EXTENSION_TOML_DATA["package"]["keywords"],
    install_requires=INSTALL_REQUIRES,
    extras_require=EXTRAS_REQUIRE,
    license="Apache-2.0",
    include_package_data=True,
    python_requires=">=3.12",
    classifiers=[
        "Natural Language :: English",
        "Programming Language :: Python :: 3.12",
        "Isaac Sim :: 6.0.0",
    ],
    zip_safe=False,
)