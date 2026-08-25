"""Compatibility shim: CRATe filter is chimGrinder (RNAStripedHyena + classifier)."""

from .chimgrinder import (  # noqa: F401
    ChimGrinder,
    ChimGrinder as CRATe,
    count_parameters,
    encode_junction_window,
    load_chimgrinder,
    load_chimgrinder as load_pretrained_model,
)
