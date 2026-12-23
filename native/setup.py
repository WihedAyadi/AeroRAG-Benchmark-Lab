import os
import sys

from pybind11.setup_helpers import Pybind11Extension
from setuptools import setup

# Standalone Python builds may name a compiler that was only present on
# their build host. Respect the user's toolchain and use the system C++ driver.
if sys.platform != "win32":
    os.environ.setdefault("CC", "cc")
    os.environ.setdefault("CXX", "c++")

# BM25 must retain the reference implementation's floating-point operation order.
setup(
    ext_modules=[
        Pybind11Extension(
            "aerorag_native",
            ["retrieval.cpp"],
            depends=["retrieval.hpp", "mentions.hpp", "builder.hpp"],
            cxx_std=17,
            extra_compile_args=(
                ["/O2", "/fp:strict", "/utf-8"]
                if sys.platform == "win32"
                else ["-O3", "-fno-fast-math", "-ffp-contract=off", "-Wall", "-Wextra"]
            ),
        )
    ]
)
