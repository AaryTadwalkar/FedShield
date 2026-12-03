from dataclasses import replace
import pickle

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
import numpy as np
import pytest

import canonical_aggregation_v1 as c
import secure_bfv_v1 as s


BANKS = ("a", "b", "c", "d", "e")
WEIGHTS = (8, 1, 1, 1, 1)


@pytest.fixture(scope="module")
def session():
    specs, authority, coordinator, verifier, clients, recipient = s.provision(BANKS, "boosted", "f32-schema", (WEIGHTS,))
    spec = specs[0]
    small = np.nextafter(np.float32(0), np.float32(1))
    maximum = np.finfo(np.float32).max
    values = np.resize(np.array([maximum, -maximum, small, -small, +0., -0.], dtype=np.float32), 4289)
    updates = [values.copy() for _ in BANKS]
    updates[1][::2] *= -1
    packets = [clients[b].seal(spec, vector, weight)[0]
               for b, vector, weight in zip(BANKS, updates, WEIGHTS, strict=True)]
    return spec, authority, coordinator, verifier, clients, packets, updates, recipient


def test_bound_denominator_and_mixed_signed_carries():
    s.check_config()
    extrema = np.full(s.PARAMETERS, np.finfo(np.float32).max, dtype=np.float32)
    slots = [d * c.CLIENTS for chunk in s.pack(extrema, c.MAX_WEIGHT) for d in chunk]
    values, denominator = s.unpack(slots, c.MAX_TOTAL)
    assert denominator == c.MAX_TOTAL and values == [c.MAX_NUMERATOR] * s.PARAMETERS
    slots[1] = s.BOUND + 1
    with pytest.raises(ValueError, match="limb"):
        s.unpack(slots, c.MAX_TOTAL)
    slots[1] = 0
    with pytest.raises(ValueError, match="denominator"):
        s.unpack(slots, c.MAX_TOTAL - 1)
    slots[-1] = 1
    with pytest.raises(ValueError, match="padding"):
        s.unpack(slots, c.MAX_TOTAL)
    # A limb can exceed the base without wrapping modulo the plaintext modulus.
    folded = [s.RADIX + 3, -2] + [0] * (s.LIMBS - 2)
    assert s.combine_digits(folded) == 3 - s.RADIX


@pytest.mark.parametrize("problem,message", [
    ("duplicate", "Duplicate"),
    ("missing", "Missing"),
    ("unknown", "Unauthorized bank"),
    ("schema", "Wrong round"),
    ("round", "Wrong round"),
    ("weight", "Wrong round"),
    ("forged", "Invalid signature"),
    ("chunks", "ciphertext count"),
])
def test_authentication_and_round_envelope(session, problem, message):
    spec, _, coordinator, _, _, packets, _, _ = session
    bad = packets.copy()
    p = bad[0]
    if problem == "duplicate":
        bad.append(p)
    elif problem == "missing":
        bad.pop()
    elif problem == "unknown":
        bad[0] = replace(p, bank="outsider")
    elif problem == "schema":
        bad[0] = replace(p, round=replace(spec, schema="wrong"))
    elif problem == "round":
        bad[0] = replace(p, round=replace(spec, index=2))
    elif problem == "weight":
        bad[0] = replace(p, weight=7)
    elif problem == "forged":
        bad[0] = replace(p, signature=b"\0" * 64)
    else:
        bad[0] = replace(p, chunks=p.chunks[1:])
    with pytest.raises(ValueError, match=message):
        coordinator.aggregate(spec, bad)


def test_independent_recomputation_and_one_time_custody_release(session):
    spec, custodian, coordinator, verifier, _, packets, updates, recipient = session
    assert not coordinator.context.has_secret_key()
    assert not verifier.context.has_secret_key()
    with pytest.raises(TypeError, match="never"):
        pickle.dumps(custodian)
    aggregate, _ = coordinator.aggregate(spec, reversed(packets))
    with pytest.raises(ValueError, match="unauthorized"):
        custodian.release(packets[0].chunks, None, b"")
    with pytest.raises(ValueError, match="recomputed"):
        verifier.approve(spec, packets, packets[0].chunks)
    proof, _ = verifier.approve(spec, packets, aggregate)
    with pytest.raises(ValueError, match="repeated"):
        verifier.approve(spec, packets, aggregate)
    with pytest.raises(ValueError, match="different ciphertext"):
        custodian.release(packets[0].chunks, proof, recipient.request(proof))
    with pytest.raises(ValueError, match="Invalid signature"):
        custodian.release(aggregate, replace(proof, signature=b"x"*64), recipient.request(proof))
    with pytest.raises(ValueError, match="Invalid signature"):
        impostor = s.ModelRecipient(Ed25519PrivateKey.generate())
        custodian.release(aggregate, proof, impostor.request(proof))
    release = custodian.release(aggregate, proof, recipient.request(proof))
    ref = c.aggregate(updates, WEIGHTS)
    words = [sum(w * x for w, x in zip(WEIGHTS, column, strict=True))
             for column in zip(*(c.encode_f32(v) for v in updates), strict=True)]
    assert release.numerator_hash == s.numerator_digest(words, 12)
    assert release.denominator == 12 and release.noise_bits > 0
    np.testing.assert_array_equal(release.model.view(np.uint32), ref.view(np.uint32))
    with pytest.raises(ValueError, match="repeated"):
        custodian.release(aggregate, proof, recipient.request(proof))


def test_in_range_authentic_but_wrong_encrypted_denominator_fails_closed(monkeypatch):
    specs, custodian, coordinator, verifier, clients, recipient = s.provision(BANKS, "sample", "f32-schema", ([1]*5,))
    spec = specs[0]
    original = s.pack
    vector = np.zeros(s.PARAMETERS, dtype=np.float32)
    packets = [clients[b].seal(spec, vector, 1)[0] for b in BANKS[1:]]
    # Test-only controlled compromised bank signs ciphertexts with a wrong sum.
    monkeypatch.setattr(s, "pack", lambda v, w: original(v, 2))
    packets.append(clients[BANKS[0]].seal(spec, vector, 1)[0])
    aggregate, _ = coordinator.aggregate(spec, packets)
    proof, _ = verifier.approve(spec, packets, aggregate)
    with pytest.raises(ValueError, match="denominator"):
        custodian.release(aggregate, proof, recipient.request(proof))
    with pytest.raises(ValueError, match="repeated"):
        custodian.release(aggregate, proof, recipient.request(proof))


def test_signature_is_context_and_schema_bound(session):
    spec, _, coordinator, _, _, packets, _, _ = session
    key = Ed25519PrivateKey.generate().public_key()
    outsider = s.KeyCustodian(key, key)
    with pytest.raises(ValueError, match="context"):
        coordinator.aggregate(replace(spec, context_id=outsider.context_id), packets)
    with pytest.raises(ValueError, match="signature"):
        coordinator.aggregate(spec, [replace(packets[0], signature=packets[1].signature), *packets[1:]])
