"""CLI model names and lazy imports."""

MODEL_NAMES = {"hyperbolic": "HyperEvoGen", "euclidean": "EucEvoGen"}


def get_model_class(version):
    if version == "hyperbolic":
        from HyperEvoGen import HyperEvoGen

        return HyperEvoGen

    if version == "euclidean":
        from EucEvoGen import EucEvoGen

        return EucEvoGen

    raise ValueError(f"Unknown EvoGen version: {version}")
