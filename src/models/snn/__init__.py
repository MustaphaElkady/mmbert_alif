"""Spiking Neural Network (ALIF / LIF) layers and Stage 3 Token Routers."""

from src.models.snn.alif_layers import (
    HAS_SPIKINGJELLY_CUPY,
    ATanSurrogate,
    FastSigmoidSurrogate,
    UnidirectionalALIFLayer,
    BidirectionalALIFLayer,
)
from src.models.snn.bialif_router import (
    BiALIFTokenRouter,
    ResidualBypassModule,
    compute_token_adjacency_rate,
    select_and_pack_tokens,
)
from src.models.snn.continuous_router import (
    TopKMLPRouter,
    assert_router_param_parity,
    find_matched_mlp_hidden_dim,
)
from src.models.snn.routed_mmbert import (
    RoutedMmBertEncoder,
    RoutedMmBertTaskModel,
    build_position_aware_4d_masks,
)

__all__ = [
    "HAS_SPIKINGJELLY_CUPY",
    "ATanSurrogate",
    "FastSigmoidSurrogate",
    "UnidirectionalALIFLayer",
    "BidirectionalALIFLayer",
    "BiALIFTokenRouter",
    "ResidualBypassModule",
    "compute_token_adjacency_rate",
    "select_and_pack_tokens",
    "TopKMLPRouter",
    "assert_router_param_parity",
    "find_matched_mlp_hidden_dim",
    "RoutedMmBertEncoder",
    "RoutedMmBertTaskModel",
    "build_position_aware_4d_masks",
]
