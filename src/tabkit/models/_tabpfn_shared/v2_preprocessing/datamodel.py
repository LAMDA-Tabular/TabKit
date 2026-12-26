# Adapted from Prior Labs TabPFN e1a3550 for TabKit.
#  Copyright (c) Prior Labs GmbH 2026.

"""Data model for the preprocessing pipeline."""

from __future__ import annotations

import dataclasses
from enum import Enum

from ..feature_names import make_names_unique


def _default_input_feature_names(num_features: int) -> list[str]:
    """Build default input feature names for unnamed features.

    Args:
        num_features (int): Number of names to generate.

    Returns:
        ["f0", "f1", ... ,"f{num_features-1}"]
    """
    return [f"f{i}" for i in range(num_features)]


class FeatureModality(str, Enum):
    """The modality of a feature.

    This denotes what the column actually represents, not how it is stored. For
    instance, a numerical dtype could represent numerical features
    or categorical features, while a string could represent categorical
    or text features.
    """

    NUMERICAL = "numerical"
    CATEGORICAL = "categorical"
    TEXT = "text"
    CONSTANT = "constant"


@dataclasses.dataclass
class Feature:
    """A single feature with its name and modality.

    Warning: features are computed/updated at `fit()`-time only.

    Attributes:
        name: The name of the feature. Should be unique inside any given FeatureSchema.
        modality: The modality (type) of the feature.
        ancestor: Name of the feature that this feature is derived from, if applicable.
        non_constant_with_inf: When True, the column must not be treated as constant
            even if it looks constant during preprocessing. Set for
            ``passthrough_inf`` columns whose +/-inf are temporarily NaN'd while
            the steps run but which carry more than one distinct non-finite
            value (so they are genuinely non-constant once restored). Honoured by
            :class:`RemoveConstantFeaturesStep`.
        is_group_id: Whether this is the feature that ``group_col`` encodes.
    """

    name: str
    modality: FeatureModality
    ancestor: str | None = None
    non_constant_with_inf: bool = False
    is_group_id: bool = False


@dataclasses.dataclass
class FeatureSchema:
    """Metadata about the features in the dataset.

    Uses a single list of Feature objects to track the features in the dataset, where
    position in the list corresponds to column index. Provides utilities
    for tracking which columns represent which modality, and for updating
    this mapping as preprocessing steps transform the data.

    Feature-name uniqueness is an invariant of any schema, guaranteed by
    construction (names come from the input columns or from a transform plus an
    index, see ``append_columns``). Prefer the
    methods that return new instances (``append_columns``, ``remove_columns``,
    ``apply_permutation``, ...) over mutating ``features`` in place, so the
    invariant stays easy to verify at construction time in tests.

    Attributes:
        features: List of Feature objects where index = column position.
    """

    features: list[Feature] = dataclasses.field(default_factory=list)

    @classmethod
    def from_only_categorical_indices(
        cls,
        categorical_indices: list[int],
        num_columns: int,
        names: list[str] | None = None,
    ) -> FeatureSchema:
        """Create FeatureSchema from only categorical indices.

        Other columns are numerical.

        Args:
            categorical_indices: Output column indices that are categorical.
            num_columns: Total number of output columns.
            names: Names for the output columns (in output order). If ``None``,
                positional ``f{i}`` names are generated. Callers that reorder
                columns are responsible for passing names already in output order.
        """
        numerical_indices = [
            i for i in range(num_columns) if i not in categorical_indices
        ]
        if not numerical_indices and not categorical_indices:
            return cls(features=[])

        chosen_names = names or _default_input_feature_names(num_columns)
        if len(chosen_names) != num_columns:
            raise ValueError(f"Expected {num_columns} names, got {len(chosen_names)}")

        features: list[Feature | None] = [None] * num_columns
        for idx in categorical_indices:
            features[idx] = Feature(
                name=chosen_names[idx], modality=FeatureModality.CATEGORICAL
            )
        for idx in numerical_indices:
            features[idx] = Feature(
                name=chosen_names[idx], modality=FeatureModality.NUMERICAL
            )

        return cls(features=features)  # type: ignore[arg-type]

    @property
    def feature_names(self) -> list[str | None]:
        """Get list of feature names (derived from features list)."""
        return [f.name for f in self.features]

    @property
    def num_columns(self) -> int:
        """Get the total number of columns."""
        return len(self.features)

    def indices_for(self, modality: FeatureModality) -> list[int]:
        """Get column indices for a single modality."""
        return [i for i, f in enumerate(self.features) if f.modality == modality]

    def append_columns(
        self,
        modality: FeatureModality,
        num_new: int,
        names: list[str] | None = None,
        *,
        name_prefix: str | None = None,
    ) -> FeatureSchema:
        """Return new schema with additional columns appended.

        Appended names are made unique against the names already in this schema,
        so features added by preprocessing steps never collide with input
        features or with each other.

        Args:
            modality: The modality for the new columns.
            num_new: Number of new columns to add.
            names: Explicit names for the new columns. If ``None``, names are
                generated as ``"{name_prefix}_{i}"``.
            name_prefix: Prefix used to generate names when ``names`` is ``None``.
                Defaults to ``"added"``. Should identify the producing transform
                (e.g. ``"svd"``, ``"fingerprint"``) so generated names are
                self-describing.

        Returns:
            New FeatureSchema instance with added features.
        """
        if names is None:
            prefix = name_prefix or "added"
            names = [f"{prefix}_{i}" for i in range(num_new)]
        if len(names) != num_new:
            raise ValueError(f"Expected {num_new} names, got {len(names)}")

        unique_names = make_names_unique(names, existing=self.feature_names)
        new_features = self.features + [
            Feature(name=name, modality=modality) for name in unique_names
        ]
        return FeatureSchema(features=new_features)

    def slice_for_indices(self, indices: list[int]) -> FeatureSchema:
        """Create schema for a subset of columns, remapping to 0-based indices.

        When slicing columns from an array, this method creates new schema
        where the selected columns are remapped to positions 0, 1, 2, etc.

        Args:
            indices: The column indices being selected (in original indexing).

        Returns:
            New FeatureSchema with features at the selected indices.
        """
        return FeatureSchema(features=[self.features[i] for i in indices])

    def remove_columns(self, indices_to_remove: list[int]) -> FeatureSchema:
        """Return new schema with specified columns removed."""
        remove_set = set(indices_to_remove)
        return FeatureSchema(
            features=[f for i, f in enumerate(self.features) if i not in remove_set]
        )

    def apply_permutation(self, permutation: list[int]) -> FeatureSchema:
        """Apply a column permutation to the schema."""
        _validate_permutation(permutation)
        return FeatureSchema(features=[self.features[i] for i in permutation])


def _validate_permutation(permutation: list[int]) -> None:
    """Ensure a permutation is valid."""
    if len(permutation) != len(set(permutation)):
        raise ValueError("Permutation is not valid: contains duplicates.")
    if any(i < 0 or i >= len(permutation) for i in permutation):
        raise ValueError("Permutation is not valid: contains indices out of range.")
