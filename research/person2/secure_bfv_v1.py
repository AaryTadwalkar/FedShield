"""Signed-limb BFV aggregation with independently attested releases."""

from dataclasses import dataclass
from hashlib import sha256
import json
from threading import Lock
from time import perf_counter
from uuid import uuid4

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
import tenseal as ts
import tenseal.sealapi as seal

import canonical_aggregation_v1 as canonical
from prototype_bfv_v1 import DEGREE, LIMBS, PARAMETERS, RADIX, WIDTH, combine_digits, raw_values, signed_digits


VERSION = "bfv-signed-limb-v1"
MODULUS = 16760833
COEFF_BITS = (43, 43, 44, 44, 44)
BOUND = canonical.CLIENTS * (RADIX - 1)
CHUNKS = (WIDTH * LIMBS + DEGREE - 1) // DEGREE
MAX_CIPHERTEXT_BYTES = 1_000_000


def frame(*fields):
    return json.dumps(fields, ensure_ascii=True, separators=(",", ":"), sort_keys=True).encode("utf-8")


def digest(chunks):
    h = sha256()
    for chunk in chunks:
        h.update(len(chunk).to_bytes(8, "little"))
        h.update(chunk)
    return h.hexdigest()


def numerator_digest(values, denominator):
    h = sha256(denominator.to_bytes(8, "little"))
    for n in values:
        h.update(n.to_bytes(40, "little", signed=True))
    return h.hexdigest()


def check_config():
    if MODULUS <= 2 * BOUND or MODULUS % (2 * DEGREE) != 1 or RADIX**LIMBS <= canonical.MAX_NUMERATOR:
        raise ValueError("Insufficient modular or radix capacity")
    tc128 = tuple(p.bit_count() for p in seal.CoeffModulus.BFVDefault(DEGREE, seal.SEC_LEVEL_TYPE.TC128))
    if tc128 != COEFF_BITS or seal.PlainModulus.Batching(DEGREE, 24).value() != MODULUS:
        raise ValueError("Unexpected BFV parameters for the pinned implementation")


@dataclass(frozen=True)
class RoundSpec:
    session: str
    context_id: str
    arm: str
    index: int
    schema: str
    roster: tuple[tuple[str, int], ...]

    def __post_init__(self):
        if type(self.index) is not int or not 1 <= self.index <= 8:
            raise ValueError("Invalid round index")
        if len(self.roster) != canonical.CLIENTS or len(dict(self.roster)) != canonical.CLIENTS:
            raise ValueError("Expected unique five-bank roster")
        for _, weight in self.roster:
            canonical.checked_weight(weight)

    @property
    def denominator(self):
        return sum(w for _, w in self.roster)

    def message(self, kind, *fields):
        return frame(VERSION, canonical.VERSION, kind, self.session, self.context_id,
                     self.arm, self.index, self.schema, self.roster, fields)


@dataclass(frozen=True)
class Submission:
    bank: str
    weight: int
    round: RoundSpec
    chunks: tuple[bytes, ...]
    signature: bytes


@dataclass(frozen=True)
class Approval:
    round: RoundSpec
    aggregate_hash: str
    signature: bytes


@dataclass(frozen=True)
class Release:
    model: object
    denominator: int
    numerator_hash: str
    noise_bits: int
    seconds: dict


def validate_schedule(specs, session, context_id):
    specs = tuple(specs)
    if not specs:
        raise ValueError("Missing round schedule")
    base = specs[0]
    for i, spec in enumerate(specs, 1):
        if (spec.session, spec.context_id, spec.index, spec.arm, spec.schema) != (
            session, context_id, i, base.arm, base.schema
        ) or tuple(dict(spec.roster)) != tuple(dict(base.roster)):
            raise ValueError("Schedule changed session, version, role or round order")
    return specs


def public_context(payload):
    ctx = ts.context_from(payload, n_threads=1)
    if ctx.has_secret_key() or not ctx.has_public_key():
        raise ValueError("Expected public-only BFV context")
    return ctx


def check_chunks(chunks):
    if not isinstance(chunks, tuple) or len(chunks) != CHUNKS:
        raise ValueError("Wrong signed-limb ciphertext count")
    if any(not isinstance(ct, bytes) or not 0 < len(ct) <= MAX_CIPHERTEXT_BYTES for ct in chunks):
        raise ValueError("Invalid ciphertext framing")


def pack(vector, weight):
    values = raw_values(vector, weight)
    flat = [digit for value in values for digit in signed_digits(value)]
    flat.extend([0] * (CHUNKS * DEGREE - len(flat)))
    return [flat[i:i + DEGREE] for i in range(0, len(flat), DEGREE)]


def unpack(flat, expected_denominator):
    if len(flat) != CHUNKS * DEGREE or any(flat[WIDTH * LIMBS:]):
        raise ValueError("Invalid aggregate padding or length")
    if any(type(d) is not int or abs(d) > BOUND for d in flat):
        raise ValueError("Invalid aggregate limb")
    coordinates = [combine_digits(flat[i:i + LIMBS]) for i in range(0, WIDTH * LIMBS, LIMBS)]
    *numerators, denominator = coordinates
    if denominator != expected_denominator or not 1 <= denominator <= canonical.MAX_TOTAL:
        raise ValueError("Incorrect authorized denominator")
    if any(abs(n) > canonical.MAX_LATTICE * denominator for n in numerators):
        raise ValueError("Aggregate numerator outside the finite convex bound")
    return numerators, denominator


def verify_signature(key, signature, message):
    try:
        key.verify(signature, message)
    except InvalidSignature as exc:
        raise ValueError("Invalid signature") from exc


class Client:
    def __init__(self, bank, signing_key, public):
        self.bank = bank
        self.__signing_key = signing_key
        self.context = public_context(public)
        self.context_id = sha256(public).hexdigest()

    def seal(self, spec, vector, weight):
        if spec.context_id != self.context_id or dict(spec.roster).get(self.bank) != weight:
            raise ValueError("Client is not authorized for this context or weight")
        start = perf_counter()
        rows = pack(vector, weight)
        pack_s = perf_counter() - start
        start = perf_counter()
        chunks = tuple(ts.bfv_vector(self.context, row).serialize() for row in rows)
        encrypt_s = perf_counter() - start
        start = perf_counter()
        signature = self.__signing_key.sign(spec.message("client", self.bank, weight, digest(chunks)))
        return Submission(self.bank, weight, spec, chunks, signature), dict(
            pack_s=pack_s, encrypt_serialize_s=encrypt_s, sign_s=perf_counter() - start
        )


def authenticate(spec, submissions, keys):
    expected = dict(spec.roster)
    by_bank = {}
    for item in submissions:
        if item.bank in by_bank:
            raise ValueError("Duplicate bank contribution")
        if item.bank not in expected or item.bank not in keys:
            raise ValueError("Unauthorized bank")
        if item.round != spec or canonical.checked_weight(item.weight) != expected[item.bank]:
            raise ValueError("Wrong round, schema or weight")
        check_chunks(item.chunks)
        verify_signature(keys[item.bank], item.signature,
                         spec.message("client", item.bank, item.weight, digest(item.chunks)))
        by_bank[item.bank] = item
    if set(by_bank) != set(expected):
        raise ValueError("Missing contributions")
    return tuple(by_bank[bank] for bank in expected)


def compute_sum(context, ordered):
    def sum_chunk(contributions):
        vectors = [ts.bfv_vector_from(context, ct) for ct in contributions]
        if any(v.size() != DEGREE for v in vectors):
            raise ValueError("Wrong ciphertext logical size")
        total = vectors[0]
        for vector in vectors[1:]:
            total += vector
        return total.serialize()
    return tuple(sum_chunk(group) for group in zip(*(s.chunks for s in ordered), strict=True))


class Coordinator:
    def __init__(self, public, bank_keys):
        self.context = public_context(public)
        self.context_id = sha256(public).hexdigest()
        self.bank_keys = dict(bank_keys)

    def aggregate(self, spec, submissions):
        if spec.context_id != self.context_id:
            raise ValueError("Wrong public context")
        start = perf_counter()
        ordered = authenticate(spec, submissions, self.bank_keys)
        auth_s = perf_counter() - start
        start = perf_counter()
        aggregate = compute_sum(self.context, ordered)
        return aggregate, dict(coordinator_auth_s=auth_s, coordinator_sum_s=perf_counter() - start)


class IndependentVerifier:
    def __init__(self, public, bank_keys, signing_key, schedule):
        self.context = public_context(public)
        self.bank_keys = dict(bank_keys)
        self.__signing_key = signing_key
        schedule = tuple(schedule)
        if not schedule:
            raise ValueError("Missing verifier schedule")
        self.__schedule = validate_schedule(schedule, schedule[0].session, sha256(public).hexdigest())
        self.__next = 0
        self.__lock = Lock()

    def approve(self, spec, submissions, proposal):
        with self.__lock:
            if self.__next >= len(self.__schedule) or self.__schedule[self.__next] != spec:
                raise ValueError("Verifier rejected unauthorized or repeated round")
            start = perf_counter()
            check_chunks(proposal)
            ordered = authenticate(spec, submissions, self.bank_keys)
            auth_s = perf_counter() - start
            start = perf_counter()
            independent = compute_sum(self.context, ordered)
            if independent != proposal:
                raise ValueError("Coordinator ciphertext differs from independently recomputed aggregate")
            proof_hash = digest(independent)
            signature = self.__signing_key.sign(spec.message("verified-aggregate", proof_hash))
            self.__next += 1
            return Approval(spec, proof_hash, signature), dict(
                verifier_auth_s=auth_s, verifier_recompute_s=perf_counter() - start
            )


class ModelRecipient:
    """Pinned controller identity authorized to receive a released global model."""

    def __init__(self, signing_key):
        self.__signing_key = signing_key

    def request(self, approval):
        return self.__signing_key.sign(
            approval.round.message("model-recipient", approval.aggregate_hash)
        )


class KeyCustodian:
    def __init__(self, verifier_key, recipient_key):
        check_config()
        self.session = uuid4().hex
        self.__private = ts.context(ts.SCHEME_TYPE.BFV, DEGREE, plain_modulus=MODULUS,
                                    coeff_mod_bit_sizes=list(COEFF_BITS), n_threads=1)
        self.__decryptor = seal.Decryptor(self.__private.seal_context().data, self.__private.secret_key().data)
        self.__verifier_key = verifier_key
        self.__recipient_key = recipient_key
        self.__schedule = None
        self.__next = 0
        self.__lock = Lock()
        self.public = self.__private.serialize(save_public_key=True, save_secret_key=False,
                                               save_galois_keys=False, save_relin_keys=False)
        self.context_id = sha256(self.public).hexdigest()

    def __reduce__(self):
        raise TypeError("BFV custodian must never be serialized")

    def authorize_schedule(self, specs):
        with self.__lock:
            if self.__schedule is not None:
                raise ValueError("Schedule is already frozen")
            self.__schedule = validate_schedule(specs, self.session, self.context_id)

    def release(self, chunks, approval, delivery_signature):
        with self.__lock:
            start = perf_counter()
            if (not isinstance(approval, Approval) or self.__schedule is None
                    or self.__next >= len(self.__schedule)
                    or approval.round != self.__schedule[self.__next]):
                raise ValueError("Custodian rejected unauthorized or repeated round")
            spec = approval.round
            check_chunks(chunks)
            if digest(chunks) != approval.aggregate_hash:
                raise ValueError("Authorization is bound to different ciphertext bytes")
            verify_signature(self.__verifier_key, approval.signature,
                             spec.message("verified-aggregate", approval.aggregate_hash))
            verify_signature(self.__recipient_key, delivery_signature,
                             spec.message("model-recipient", approval.aggregate_hash))
            self.__next += 1  # Consume authorization before any key operation.
            auth_s = perf_counter() - start
            start = perf_counter()
            flattened, budgets = [], []
            for ct in chunks:
                vector = ts.bfv_vector_from(self.__private, ct)
                if vector.size() != DEGREE:
                    raise ValueError("Invalid aggregate slot count")
                budget = min(self.__decryptor.invariant_noise_budget(x) for x in vector.ciphertext())
                if budget <= 0:
                    raise ArithmeticError("BFV noise budget exhausted")
                budgets.append(budget)
                flattened.extend(vector.decrypt())
            decrypt_s = perf_counter() - start
            start = perf_counter()
            values, denominator = unpack(flattened, spec.denominator)
            result = canonical.decode_aggregate(values, denominator)
            return Release(result, denominator, numerator_digest(values, denominator), min(budgets), dict(
                custodian_auth_s=auth_s, decrypt_and_noise_s=decrypt_s, reconstruct_s=perf_counter() - start
            ))


def provision(banks, arm, schema, schedule):
    """Build logically separated roles with fresh participant and verifier identities."""
    verifier_key = Ed25519PrivateKey.generate()
    recipient_key = Ed25519PrivateKey.generate()
    signers = {bank: Ed25519PrivateKey.generate() for bank in banks}
    keys = {bank: signer.public_key() for bank, signer in signers.items()}
    custodian = KeyCustodian(verifier_key.public_key(), recipient_key.public_key())
    specs = tuple(
        RoundSpec(custodian.session, custodian.context_id, arm, i, schema, tuple(zip(banks, weights, strict=True)))
        for i, weights in enumerate(schedule, 1)
    )
    custodian.authorize_schedule(specs)
    coordinator = Coordinator(custodian.public, keys)
    verifier = IndependentVerifier(custodian.public, keys, verifier_key, specs)
    clients = {bank: Client(bank, key, custodian.public) for bank, key in signers.items()}
    return specs, custodian, coordinator, verifier, clients, ModelRecipient(recipient_key)
