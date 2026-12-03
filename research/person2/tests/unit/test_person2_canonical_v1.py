from fractions import Fraction
import itertools

import numpy as np
import pytest

import canonical_aggregation_v1 as c
from ckks_reconstruction_audit import exact_policy, round_fraction, floating_sum
from prototype_bfv_v1 import LIMBS, RADIX, combine_digits, crt_plan, signed_digits, signed_residue


def floats(words):
    return np.asarray(words, dtype=np.uint32).view(np.float32)


def test_finite_bound_and_signed_zero_encoding():
    values = floats([0, c.SIGN, 1, c.SIGN | 1, 0x00800000, 0x7F7FFFFF, 0xFF7FFFFF])
    assert c.encode_f32(values) == [0, 0, 1, -1, 1 << 23, c.MAX_LATTICE, -c.MAX_LATTICE]
    actual = c.aggregate([values] * 5, [c.MAX_WEIGHT] * 5).view(np.uint32)
    np.testing.assert_array_equal(actual, [0, 0, 1, c.SIGN | 1, 0x00800000, 0x7F7FFFFF, 0xFF7FFFFF])


@pytest.mark.parametrize("n,d,word", [
    (1, 2, 0), (-1, 2, c.SIGN), (3, 2, 2), (-3, 2, c.SIGN | 2),
    ((1 << 24) - 1, 2, 0x00800000),
    ((1 << 25) - 1, 2, 0x01000000),
])
def test_midpoints_including_subnormal_and_exponent_carry(n, d, word):
    assert c.round_word(n, d) == word


def test_invalid_domain_rejected():
    for weight in (0, -1, True, 1., c.MAX_WEIGHT + 1):
        with pytest.raises(ValueError):
            c.checked_weight(weight)
    for value in (np.nan, np.inf, -np.inf):
        with pytest.raises(ValueError):
            c.encode_f32(np.array([value], dtype=np.float32))
    with pytest.raises(ValueError):
        c.encode_f32(np.array([3.], dtype=np.float64))
    for invalid in (0, c.MAX_TOTAL + 1):
        with pytest.raises(ValueError):
            c.round_word(1, invalid)
    with pytest.raises(ValueError):
        c.round_word(c.MAX_NUMERATOR + 1, c.MAX_TOTAL)
    with pytest.raises(ValueError):
        c.aggregate([floats([0])] * 4, [1] * 4)


def test_cancellation_and_all_orders():
    vectors = [floats([0x7F7FFFFF, 0xFF7FFFFF]), floats([0xFF7FFFFF, 0x7F7FFFFF]),
               floats([1, c.SIGN | 1]), floats([0, c.SIGN]), floats([c.SIGN, 0])]
    weights = [8, 8, 8, 1, 1]
    for order in itertools.permutations(range(5)):
        result = c.aggregate([vectors[i] for i in order], [weights[i] for i in order])
        np.testing.assert_array_equal(result.view(np.uint32), [0, c.SIGN])
    np.testing.assert_array_equal(c.aggregate(vectors, [1, 1, 2, 1, 1]).view(np.uint32), [0, c.SIGN])


def test_random_raw_bit_patterns_against_fraction_oracle():
    rng = np.random.default_rng(42)
    words = rng.integers(0, 2**32, size=(5, 1000), dtype=np.uint32)
    words[(words & 0x7F800000) == 0x7F800000] ^= np.uint32(1 << 23)
    vectors = words.view(np.float32)
    weights = [c.MAX_WEIGHT, 8, 1, 7, 29]
    expected, _ = exact_policy(vectors, weights)
    np.testing.assert_array_equal(c.aggregate(vectors, weights).view(np.uint32), expected.view(np.uint32))


def test_exact_check_catches_binary64_double_rounding():
    # Just above a halfway point at 1.0, with a denominator permitted by v1.
    d = (1 << 34) - 1
    midpoint = (1 << 149) + (1 << 125)
    n = midpoint * d + 1
    assert np.float32(float(Fraction(n, d << 149))) == 1.
    assert c.round_word(n, d) == 0x3F800001
    expected, _ = round_fraction(Fraction(n, d << 149))
    assert expected.view(np.uint32) == c.round_word(n, d)


def test_source_boost_midpoint_legacy_disagreement():
    weights = [8, 1, 1, 1, 1]
    vectors = [np.array([.25 + i * 2**-26], dtype=np.float32) for i in (-3, -2, -2, -2, 0)]
    actual = c.aggregate(vectors, weights)
    legacy = floating_sum(vectors, [w / 12 for w in weights]).astype(np.float32)
    assert np.nextafter(legacy[0], np.float32(np.inf)) == actual[0]


def test_integer_transport_boundary_and_signed_crt():
    vals = [c.MAX_NUMERATOR, -c.MAX_NUMERATOR, 0, 1, -1]
    for n in vals:
        assert combine_digits(signed_digits(n)) == n
    with pytest.raises(ValueError):
        signed_digits(c.MAX_NUMERATOR + 1)
    with pytest.raises(ValueError):
        combine_digits([c.CLIENTS * RADIX] * LIMBS)
    m, basis = crt_plan([11, 13, 17])
    assert signed_residue(sum(((-109) % p) * b for p, b in zip([11, 13, 17], basis)), m) == -109


def test_raw_round_policy_and_trigger():
    banks = ["A", "B", "C", "D", "E"]
    meta = {"banks": {"C": {"emerging_ato_rows": 0}}}
    assert c.raw_policy("sample", meta, [1, 4, 3, 2, 1], banks, "C") == [1, 4, 3, 2, 1]
    assert c.raw_policy("source_boost", meta, [1] * 5, banks, "C") == [1] * 5
    meta["banks"]["C"]["emerging_ato_rows"] = 1
    assert c.raw_policy("source_boost", meta, [1] * 5, banks, "C") == [1, 1, 8, 1, 1]
