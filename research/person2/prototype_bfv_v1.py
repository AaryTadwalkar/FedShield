"""Synthetic-only BFV feasibility prototype for canonical-rational-f32-v1."""

import argparse
import json
from math import prod
from pathlib import Path
from time import perf_counter

import numpy as np
import tenseal as ts
import tenseal.sealapi as seal

import canonical_aggregation_v1 as canonical


VERSION = "bfv-exact-prototype-v1"
DEGREE = 8192
RADIX = 1 << 20
LIMBS = (canonical.MAX_NUMERATOR.bit_length() + 19) // 20
PARAMETERS = 4289
WIDTH = PARAMETERS + 1


def signed_digits(value):
    if not isinstance(value, int) or abs(value) > canonical.MAX_NUMERATOR:
        raise ValueError("Value exceeds the universal numerator bound")
    sign = -1 if value < 0 else 1
    mag = abs(value)
    return [sign * ((mag >> (20 * i)) & (RADIX - 1)) for i in range(LIMBS)]


def combine_digits(digits):
    if len(digits) != LIMBS or any(abs(x) > canonical.CLIENTS * (RADIX - 1) for x in digits):
        raise ValueError("Invalid aggregate digit")
    return sum(digit << (20 * i) for i, digit in enumerate(digits))


def signed_residue(value, modulus):
    residue = value % modulus
    return residue if residue <= modulus // 2 else residue - modulus


def crt_plan(moduli):
    combined = prod(moduli)
    return combined, [(combined // p) * pow(combined // p, -1, p) for p in moduli]


def raw_values(update, weight):
    numerator, denominator = canonical.weighted_contribution(update, weight)
    if len(numerator) != PARAMETERS:
        raise ValueError("Expected the 4,289-parameter fixture")
    return (*numerator, denominator)


class SyntheticAuthority:
    """Owns synthetic fixture keys. Only summed vectors are routed to decode."""

    def __init__(self, modulus):
        coeff_bits = [q.bit_count() for q in seal.CoeffModulus.BFVDefault(DEGREE, seal.SEC_LEVEL_TYPE.TC128)]
        self.__private = ts.context(ts.SCHEME_TYPE.BFV, DEGREE, plain_modulus=modulus,
                                    coeff_mod_bit_sizes=coeff_bits, n_threads=1)

    def __reduce__(self):
        raise TypeError("Secret-bearing context must never be serialized")

    def public_bytes(self):
        return self.__private.serialize(save_public_key=True, save_secret_key=False,
                                        save_galois_keys=False, save_relin_keys=False)

    def decode_sum(self, encrypted_sum):
        vector = ts.bfv_vector_from(self.__private, encrypted_sum)
        decryptor = seal.Decryptor(self.__private.seal_context().data, self.__private.secret_key().data)
        budget = min(decryptor.invariant_noise_budget(chunk) for chunk in vector.ciphertext())
        if budget <= 0:
            raise ArithmeticError("BFV aggregate noise budget exhausted")
        return vector.decrypt(), budget


def aggregate_serialized(public, payloads):
    if len(payloads) != canonical.CLIENTS:
        raise ValueError("Full synthetic roster required")
    vectors = [ts.bfv_vector_from(public, payload) for payload in payloads]
    total = vectors[0]
    for vector in vectors[1:]:
        total += vector
    return total.serialize()


def benchmark(encoding, fixtures):
    if encoding == "limbs":
        moduli = [seal.PlainModulus.Batching(DEGREE, 24).value()]
        assert DEGREE < WIDTH * LIMBS and moduli[0] > 2 * canonical.CLIENTS * (RADIX - 1)
    else:
        moduli = [mod.value() for mod in seal.CoeffModulus.Create(DEGREE, [46] * 7)]
        assert len(set(moduli)) == 7 and all(p % (2 * DEGREE) == 1 for p in moduli)
        combined, basis = crt_plan(moduli)
        assert combined > 2 * canonical.MAX_NUMERATOR
    start = perf_counter()
    authorities = [SyntheticAuthority(modulus) for modulus in moduli]
    setup = perf_counter() - start
    start = perf_counter()
    public_bytes = [authority.public_bytes() for authority in authorities]
    public_contexts = [ts.context_from(payload, n_threads=1) for payload in public_bytes]
    assert all(ctx.is_public() and not ctx.has_secret_key() and not ctx.has_relin_keys()
               and not ctx.has_galois_keys() for ctx in public_contexts)
    distribution_setup = perf_counter() - start
    coeff_bits = [q.bit_count() for q in seal.CoeffModulus.BFVDefault(DEGREE, seal.SEC_LEVEL_TYPE.TC128)]
    def public_messages(values, modulus_index):
        if encoding == "limbs":
            flat = [d for value in values for d in signed_digits(value)]
            return [flat[i:i + DEGREE] for i in range(0, len(flat), DEGREE)]
        return [[signed_residue(value, moduli[modulus_index]) for value in values]]

    cases = {}
    for name, (vectors, weights) in fixtures.items():
        start = perf_counter()
        values = [raw_values(v, w) for v, w in zip(vectors, weights, strict=True)]
        packed = [[public_messages(row, i) for row in values] for i in range(len(moduli))]
        pack_s = perf_counter() - start
        start = perf_counter()
        uploads = [
            [[ts.bfv_vector(public, chunk).serialize() for chunk in row] for row in messages]
            for public, messages in zip(public_contexts, packed, strict=True)
        ]
        encrypt_s = perf_counter() - start
        start = perf_counter()
        summed = [
            [aggregate_serialized(public, group) for group in zip(*by_bank, strict=True)]
            for public, by_bank in zip(public_contexts, uploads, strict=True)
        ]
        sum_s = perf_counter() - start
        start = perf_counter()
        aggregate_slots = []
        budgets = []
        for authority, chunks in zip(authorities, summed, strict=True):
            values_for_modulus = []
            for chunk in chunks:
                slots, budget = authority.decode_sum(chunk)
                values_for_modulus.extend(slots)
                budgets.append(budget)
            aggregate_slots.append(values_for_modulus)
        decrypt_s = perf_counter() - start
        start = perf_counter()
        if encoding == "limbs":
            flattened, = aggregate_slots
            decoded = [combine_digits(flattened[i:i + LIMBS]) for i in range(0, len(flattened), LIMBS)]
        else:
            decoded = [
                signed_residue(sum(v * b for v, b in zip(values_at_slot, basis, strict=True)), combined)
                for values_at_slot in zip(*aggregate_slots, strict=True)
            ]
        expected = [sum(column) for column in zip(*values, strict=True)]
        if decoded != expected:
            raise ArithmeticError("BFV failed exact integer reconstruction")
        final = canonical.decode_aggregate(decoded[:-1], decoded[-1])
        np.testing.assert_array_equal(final.view(np.uint32), canonical.aggregate(vectors, weights).view(np.uint32))
        recovery_s = perf_counter() - start
        cases[name] = dict(
            ciphertexts_per_client=sum(len(group[0]) for group in uploads),
            upload_bytes=sum(len(ct) for group in uploads for client in group for ct in client),
            aggregate_bytes=sum(len(ct) for group in summed for ct in group),
            pack_s=pack_s, encrypt_five_s=encrypt_s, aggregate_s=sum_s,
            authority_decrypt_and_noise_check_s=decrypt_s, recover_and_verify_s=recovery_s,
            noise_budget_min_bits=min(budgets), noise_budget_max_bits=max(budgets),
            exact_integers=WIDTH, bitwise_float32_parameters=PARAMETERS,
        )
    return dict(prototype=VERSION, encoding=encoding, degree=DEGREE,
                coeff_modulus_bits=coeff_bits, plain_moduli=moduli,
                total_plain_modulus_bits=prod(moduli).bit_length(),
                setup_context_and_keys_s=setup, serialize_load_public_s=distribution_setup,
                public_bundle_bytes=sum(map(len, public_bytes)), cases=cases)


def synthetic_inputs():
    rng = np.random.default_rng(42)
    ordinary = rng.normal(0, 0.15, (5, PARAMETERS)).astype(np.float32)
    maximum = np.finfo(np.float32).max
    subnormal = np.nextafter(np.float32(0), np.float32(1))
    extreme = np.tile(np.array([maximum, -maximum, subnormal, -subnormal, 0., -0.], np.float32),
                      (5, (PARAMETERS + 5) // 6))[:, :PARAMETERS].copy()
    extreme[1, 8:] *= -1
    extreme[2, 12:] *= -1
    return dict(source_boost_8x=(ordinary, [8, 1, 1, 1, 1]),
                uint32_max_and_extreme_float32=(extreme, [canonical.MAX_WEIGHT] * canonical.CLIENTS))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output already exists")
    started = perf_counter()
    result = [benchmark(encoding, synthetic_inputs()) for encoding in ("limbs", "crt")]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as stream:
        json.dump(dict(seconds=perf_counter()-started, measured=result), stream, indent=2)
