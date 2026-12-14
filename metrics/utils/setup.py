from pathlib import Path

import numpy as np
from setuptools import Extension, setup


source_dir = Path(__file__).resolve().parent
setup(
    name="evogen-metrics",
    version="1.0.0",
    ext_modules=[
        Extension(
            "highmarg",
            [str(source_dir / "highmarg.c"), str(source_dir / "art.c")],
            include_dirs=[np.get_include()],
        ),
        Extension(
            "seqtools",
            [str(source_dir / "seqtools.c")],
            include_dirs=[np.get_include()],
        ),
    ],
)
