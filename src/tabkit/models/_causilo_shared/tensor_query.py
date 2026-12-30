"""Replay Causilo's fitted transforms without detaching numerical queries."""

import pandas as pd
import torch

from ...modeling_outputs import fitted_tensor_output
from ...postprocessing import classification_probabilities, mean_members
from ...preprocessing.columns import ordinal_values
from ...preprocessing.numerical import rank_gaussian
from ...preprocessing.power import yeo_johnson_transform
from ...processing_config import PostprocessingConfig
from .normalization import PowerNormalizer, Rank2Gaussian


def encode_columns(table, numeric, categorical, encoder, device):
    """Only interpolation and frequency encoding need the original labels."""
    names = [table.columns[i] for i in numeric]
    if getattr(encoder, "numeric_levels", ()) or getattr(encoder, "log_counts", {}):
        labels = table.host_array(table.columns[i] for i in categorical)
        values = table.numeric_values(names, dtype=torch.float64)
        codes = torch.as_tensor(encoder.transform(labels), device=table.device)
        values = torch.cat((codes, values), dim=1)
    else:
        ordinal = getattr(encoder, "ordinal", encoder)
        levels = ordinal.categories_ if categorical else ()
        vocab = {table.columns[i]: pd.Index(v) for i, v in zip(categorical, levels, strict=True)}
        values = ordinal_values(table, names, vocab, missing=torch.nan)
    if torch.isinf(values).any():
        raise ValueError("Infinite feature values are not supported")
    return values.to(device)


def compress(values, lower, upper):
    clipped = values.clamp(values.new_tensor(lower), values.new_tensor(upper))
    return clipped + (values - clipped).asinh()


def standardize(values, scaler):
    return (values - values.new_tensor(scaler.mean_)) / values.new_tensor(scaler.scale_)


def normalize(values, transform):
    missing = values.isnan()
    x = torch.where(missing, values.new_tensor(transform.fill), values)
    x = (x - x.new_tensor(transform.center)) / x.new_tensor(transform.spread)
    normalizer = transform.normalizer
    if isinstance(normalizer, Rank2Gaussian):
        x = torch.stack([
            rank_gaussian(column, x.new_tensor(knots), x.new_tensor(probabilities))
            for column, (knots, probabilities) in zip(x.T, normalizer.knots, strict=True)
        ], dim=1)
    elif isinstance(normalizer, PowerNormalizer):
        x = yeo_johnson_transform(x, x.new_tensor(normalizer.power.lambdas_))
        x = standardize(x, normalizer.scale)
        missing = missing | ~x.isfinite()
    elif normalizer is not None:
        x = (x - x.new_tensor(normalizer.center_)) / x.new_tensor(normalizer.scale_)
    if transform.quantile_scale is not None:
        x = standardize(x, transform.quantile_scale)
    return compress(x, transform.lower, transform.upper).masked_fill(missing, torch.nan).float()


def classify(logits, classes, policy):
    scores = classification_probabilities(logits.float(), policy or PostprocessingConfig())
    return fitted_tensor_output(scores, classes)


def restore(values, scaler):
    return values.double() * float(scaler.scale_[0]) + float(scaler.mean_[0])


def regression_means(predictions, policy):
    policy = policy or PostprocessingConfig()
    return mean_members(
        predictions, policy.trim_fraction, reducer=policy.member_reducer, kind="mean"
    )
