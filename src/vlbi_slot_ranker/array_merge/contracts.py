"""Data contracts for deterministic cross-station VLBI feature and gradient merging."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from typing import Any


@dataclass(frozen=True)
class ShardGradientAccumulator:
    """Exact binary-rational accumulator for associative multi-station reduction."""

    version_id: str
    feature_dim: int
    active_count: int
    stowed_count: int
    quarantined_count: int
    weight_sum: Fraction
    weighted_loss_sum: Fraction
    bias_grad_sum: Fraction
    feature_grad_sums: tuple[Fraction, ...]
    feature_value_sums: tuple[Fraction, ...]
    canonical_keys: tuple[tuple[str, str, int, int], ...]

    @classmethod
    def empty(cls, version_id: str, feature_dim: int) -> ShardGradientAccumulator:
        zeros = tuple(Fraction(0) for _ in range(feature_dim))
        return cls(
            version_id=version_id,
            feature_dim=feature_dim,
            active_count=0,
            stowed_count=0,
            quarantined_count=0,
            weight_sum=Fraction(0),
            weighted_loss_sum=Fraction(0),
            bias_grad_sum=Fraction(0),
            feature_grad_sums=zeros,
            feature_value_sums=zeros,
            canonical_keys=(),
        )

    def combine(self, other: ShardGradientAccumulator) -> ShardGradientAccumulator:
        """Merge two shard accumulators commutatively and associatively."""
        if self.version_id != other.version_id:
            raise ValueError(
                f"Cannot merge accumulators from different versions: "
                f"'{self.version_id}' vs '{other.version_id}'."
            )
        if self.feature_dim != other.feature_dim:
            raise ValueError(
                f"Feature dimension mismatch: {self.feature_dim} vs {other.feature_dim}."
            )
        merged_grads = tuple(
            a + b for a, b in zip(self.feature_grad_sums, other.feature_grad_sums)
        )
        merged_vals = tuple(
            a + b for a, b in zip(self.feature_value_sums, other.feature_value_sums)
        )
        merged_keys = tuple(sorted(self.canonical_keys + other.canonical_keys))
        return ShardGradientAccumulator(
            version_id=self.version_id,
            feature_dim=self.feature_dim,
            active_count=self.active_count + other.active_count,
            stowed_count=self.stowed_count + other.stowed_count,
            quarantined_count=self.quarantined_count + other.quarantined_count,
            weight_sum=self.weight_sum + other.weight_sum,
            weighted_loss_sum=self.weighted_loss_sum + other.weighted_loss_sum,
            bias_grad_sum=self.bias_grad_sum + other.bias_grad_sum,
            feature_grad_sums=merged_grads,
            feature_value_sums=merged_vals,
            canonical_keys=merged_keys,
        )


@dataclass(frozen=True)
class ReducedArrayStats:
    """Finalized cross-station reduction output consumed by ranking update and reconcile."""

    version_id: str
    active_count: int
    stowed_count: int
    quarantined_count: int
    total_effective_weight: float
    mean_loss: float
    mean_bias_grad: float
    mean_feature_grads: tuple[float, ...]
    mean_feature_values: tuple[float, ...]
    canonical_key_count: int
    reduction_digest: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "version_id": self.version_id,
            "active_count": self.active_count,
            "stowed_count": self.stowed_count,
            "quarantined_count": self.quarantined_count,
            "total_effective_weight": float(self.total_effective_weight),
            "mean_loss": float(self.mean_loss),
            "mean_bias_grad": float(self.mean_bias_grad),
            "mean_feature_grads": [float(v) for v in self.mean_feature_grads],
            "mean_feature_values": [float(v) for v in self.mean_feature_values],
            "canonical_key_count": self.canonical_key_count,
            "reduction_digest": self.reduction_digest,
        }
