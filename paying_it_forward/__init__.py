"""Metrics to measure the creation, reuse, and digital stewardship of research artefacts."""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("paying-it-forward")
except PackageNotFoundError:  # package is not installed
    __version__ = "unknown"
