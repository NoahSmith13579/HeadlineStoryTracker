"""Compatibility exports for Phase 5 clustering methods."""

from hst.models.clustering import (
    CosineClusterMethod,
    CosineThresholdCluster,
    HDBSCANClusterMethod,
    HDBSCANEmbeddingCluster,
    LightGBMClusterMethod,
    LightGBMProbabilityCluster,
    NearExactClusterMethod,
    NearExactTitleCluster,
    TfidfAgglomerativeCluster,
    TfidfClusterMethod,
)

__all__ = [
    "CosineClusterMethod",
    "CosineThresholdCluster",
    "HDBSCANClusterMethod",
    "HDBSCANEmbeddingCluster",
    "LightGBMClusterMethod",
    "LightGBMProbabilityCluster",
    "NearExactClusterMethod",
    "NearExactTitleCluster",
    "TfidfAgglomerativeCluster",
    "TfidfClusterMethod",
]
