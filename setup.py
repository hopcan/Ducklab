"""Setup script for editable installation inside Isaac Lab Python environments."""

from setuptools import find_packages, setup

setup(
    name="microduck_isaaclab",
    version="0.1.0",
    description="Isaac Lab 2.x external project for Microduck walking and snowboarding.",
    package_dir={"": "source/microduck_isaaclab"},
    packages=find_packages(where="source/microduck_isaaclab"),
    python_requires=">=3.10,<3.13",
    install_requires=[
        "numpy>=1.26",
        "torch>=2.4",
    ],
)
