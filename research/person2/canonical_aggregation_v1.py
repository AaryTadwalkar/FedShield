"""Canonical rational aggregation oracle, version canonical-rational-f32-v1."""

from numbers import Integral

import numpy as np


VERSION = "canonical-rational-f32-v1"
CLIENTS = 5
MAX_WEIGHT = (1 << 32) - 1
MAX_TOTAL = CLIENTS * MAX_WEIGHT
MAX_LATTICE = ((1 << 24) - 1) << 253
MAX_NUMERATOR = MAX_TOTAL * MAX_LATTICE
SIGN = 1 << 31
FRACTION = (1 << 23) - 1


def checked_weight(weight):
    if (isinstance(weight, (bool, np.bool_)) or not isinstance(weight, Integral)
            or not 1 <= weight <= MAX_WEIGHT):
        raise ValueError("Client weight must be a positive uint32 integer")
    return int(weight)


def encode_f32(vector):
    """Represent finite native float32 values in integer units of 2**-149."""
    vector = np.asarray(vector)
    if vector.dtype != np.float32 or vector.ndim != 1 or not vector.size:
        raise ValueError("Expected a nonempty one-dimensional float32 vector")
    result = []
    for word in map(int, vector.view(np.uint32)):
        exponent = (word >> 23) & 255
        fraction = word & FRACTION
        if exponent == 255:
            raise ValueError("Nonfinite float32 parameter")
        magnitude = ((1 << 23) | fraction) << (exponent - 1) if exponent else fraction
        result.append(-magnitude if word & SIGN else magnitude)
    return result


def round_word(numerator, denominator):
    """Round (numerator / denominator) * 2**-149 directly to binary32 bits."""
    if not isinstance(numerator, int) or isinstance(numerator, bool):
        raise ValueError("Invalid numerator")
    if not isinstance(denominator, int) or isinstance(denominator, bool) or not 1 <= denominator <= MAX_TOTAL:
        raise ValueError("Invalid aggregate denominator")
    magnitude = abs(numerator)
    if magnitude > denominator * MAX_LATTICE:
        raise ValueError("Aggregate exceeds the finite float32 convex bound")

    # The exponent of the quotient in lattice units determines the local ULP.
    exponent = magnitude.bit_length() - denominator.bit_length()
    if exponent >= 23 and magnitude < denominator << exponent:
        exponent -= 1
    step = max(0, exponent - 23)
    divisor = denominator << step
    mantissa, remainder = divmod(magnitude, divisor)
    if 2 * remainder > divisor or (2 * remainder == divisor and mantissa & 1):
        mantissa += 1
    if mantissa == 1 << 24:
        step += 1
        mantissa >>= 1
    sign = SIGN if numerator < 0 else 0
    if mantissa <= FRACTION:
        return sign | mantissa
    return sign | ((step + 1) << 23) | (mantissa & FRACTION)


def weighted_contribution(vector, weight):
    weight = checked_weight(weight)
    return tuple(weight * value for value in encode_f32(vector)), weight


def decode_aggregate(numerators, denominator):
    return np.array([round_word(n, denominator) for n in numerators], dtype=np.uint32).view(np.float32)


def aggregate(vectors, weights):
    if len(vectors) != CLIENTS or len(weights) != CLIENTS:
        raise ValueError("Canonical v1 requires the full five-client roster")
    contributions = [weighted_contribution(v, w) for v, w in zip(vectors, weights, strict=True)]
    vectors_int, weights_int = zip(*contributions, strict=True)
    numerator = [sum(terms) for terms in zip(*vectors_int, strict=True)]
    return decode_aggregate(numerator, sum(weights_int))


def raw_policy(mode, round_meta, counts, banks, source_bank):
    if len(banks) != CLIENTS or len(set(banks)) != CLIENTS or len(counts) != CLIENTS:
        raise ValueError("Expected five distinct participating banks")
    if mode == "sample":
        return [checked_weight(n) for n in counts]
    if mode == "source_boost" and source_bank in banks:
        confirmed = round_meta["banks"][source_bank]["emerging_ato_rows"] > 0
        return [8 if confirmed and bank == source_bank else 1 for bank in banks]
    raise ValueError("Unsupported canonical policy")
