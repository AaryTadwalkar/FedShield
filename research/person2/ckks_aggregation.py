"""Addition-only CKKS aggregation for a fixed, trusted simulated client roster."""
from dataclasses import dataclass, field
from time import perf_counter

import numpy as np
import tenseal as ts


MODEL_SIZE = 4289
MODULUS_BITS = (60, 40, 60)
SCALE = 2**40
ABS_TOL = 1e-6
REL_L2_TOL = 1e-4


@dataclass(frozen=True)
class Packing:
    degree: int = 8192
    size: int = MODEL_SIZE
    gain_bits: int = 0

    def __post_init__(self):
        if self.degree not in (8192, 16384) or self.size != MODEL_SIZE or self.gain_bits not in (0, 16, 24):
            raise ValueError("Unsupported CKKS packing contract")

    @property
    def encoding_gain(self):
        return 2**self.gain_bits

    @property
    def lengths(self):
        slots = self.degree // 2
        return tuple(min(slots, self.size + 1 - start)
                     for start in range(0, self.size + 1, slots))


@dataclass(frozen=True)
class Aggregate:
    round_number: int
    chunks: tuple[bytes, ...]
    permit: object = field(repr=False)


class DecryptionAuthority:
    def __init__(self, packing):
        self.packing = packing
        self.__context = ts.context(
            ts.SCHEME_TYPE.CKKS, packing.degree,
            coeff_mod_bit_sizes=list(MODULUS_BITS), n_threads=1,
        )
        self.__context.global_scale = SCALE
        self.__permit = object()
        self.__last_round = 0

    def __reduce__(self):
        raise TypeError("Decryption authority cannot be serialized")

    def coordinator(self, participants):
        public = self.__context.serialize(
            save_public_key=True, save_secret_key=False,
            save_galois_keys=False, save_relin_keys=False,
        )
        return Coordinator(self.packing, public, participants, self.__permit)

    def decrypt(self, aggregate):
        if (not isinstance(aggregate, Aggregate) or aggregate.permit is not self.__permit
                or aggregate.round_number != self.__last_round + 1):
            raise ValueError("Expected authorized aggregate for the next round")
        values = np.concatenate([
            chunk.decrypt() for chunk in read_chunks(self.__context, self.packing, aggregate.chunks)
        ])
        result = normalize(values, self.packing.encoding_gain)
        self.__last_round = aggregate.round_number
        return result


def normalize(values, encoding_gain):
    if not np.isfinite(values).all() or values[-1] <= 1e-7 * encoding_gain:
        raise ValueError("Nonfinite aggregate or nonpositive encrypted denominator")
    return values[:-1] / values[-1]


def public_context(serialized):
    context = ts.context_from(serialized, n_threads=1)
    if context.is_private() or not context.has_public_key():
        raise ValueError("Expected public encryption context without a secret key")
    return context


def read_chunks(context, packing, ciphertexts):
    if len(ciphertexts) != len(packing.lengths):
        raise ValueError("Wrong ciphertext chunk count")
    for encrypted, length in zip(ciphertexts, packing.lengths, strict=True):
        if not isinstance(encrypted, bytes) or not 0 < len(encrypted) <= 2_000_000:
            raise ValueError("Invalid ciphertext payload")
        vector = ts.ckks_vector_from(context, encrypted)
        if vector.size() != length:
            raise ValueError("Wrong ciphertext chunk length or order")
        yield vector


class Encryptor:
    def __init__(self, packing, serialized_public):
        self.packing = packing
        self.context = public_context(serialized_public)

    def encrypt(self, vector, weight):
        vector = np.asarray(vector, dtype=np.float64)
        if vector.shape != (self.packing.size,) or not np.isfinite(vector).all():
            raise ValueError("Invalid model vector")
        if not np.isfinite(weight) or weight <= 1e-7:
            raise ValueError("Invalid client weight")
        packed = np.append(weight * vector, weight)
        if not np.isfinite(packed).all() or np.max(np.abs(packed)) > 1e9:
            raise ValueError("Weighted contribution exceeds encoding bound")
        packed *= self.packing.encoding_gain
        offsets = np.cumsum((0, *self.packing.lengths))
        return tuple(
            ts.ckks_vector(self.context, packed[a:b].tolist()).serialize()
            for a, b in zip(offsets[:-1], offsets[1:], strict=True)
        )


class Coordinator:
    def __init__(self, packing, serialized_public, participants, permit):
        self.packing = packing
        self.public_bytes = serialized_public
        self.context = public_context(serialized_public)
        self.participants = tuple(participants)
        if len(self.participants) < 2 or len(set(self.participants)) != len(self.participants):
            raise ValueError("Expected unique multi-client roster")
        self.__permit = permit

    def aggregate(self, round_number, updates):
        if set(updates) != set(self.participants):
            raise ValueError("Full roster required")
        sums = None
        for bank in self.participants:
            chunks = list(read_chunks(self.context, self.packing, updates[bank]))
            if sums is None:
                sums = chunks
            else:
                for aggregate, update in zip(sums, chunks, strict=True):
                    aggregate += update
        return Aggregate(round_number, tuple(chunk.serialize() for chunk in sums), self.__permit)


def benchmark(degree):
    start = perf_counter()
    packing = Packing(degree)
    banks = tuple(range(5))
    authority = DecryptionAuthority(packing)
    coordinator = authority.coordinator(banks)
    encryptor = Encryptor(packing, coordinator.public_bytes)
    setup = perf_counter() - start
    rng = np.random.default_rng(42)
    vectors = rng.normal(0, 0.5, (5, MODEL_SIZE))
    weights = np.array([1, 7, 3, 10000, 19])
    trials = []
    for round_number in range(1, 4):
        start = perf_counter()
        encrypted = {i: encryptor.encrypt(vectors[i], weights[i]) for i in banks}
        encryption = perf_counter() - start
        start = perf_counter()
        summed = coordinator.aggregate(round_number, encrypted)
        aggregation = perf_counter() - start
        start = perf_counter()
        result = authority.decrypt(summed)
        decryption = perf_counter() - start
        expected = np.average(vectors, weights=weights, axis=0)
        delta = result - expected
        absolute = float(np.max(np.abs(delta)))
        relative = float(np.linalg.norm(delta) / np.linalg.norm(expected))
        if absolute > ABS_TOL or relative > REL_L2_TOL:
            raise ArithmeticError("Synthetic CKKS fidelity gate failed")
        trials.append(dict(max_abs=absolute, relative_l2=relative, encrypt_five_s=encryption,
                           aggregate_s=aggregation, decrypt_s=decryption,
                           mean_client_bytes=sum(len(c) for chunks in encrypted.values() for c in chunks)/5,
                           aggregate_bytes=sum(map(len, summed.chunks))))
    return dict(degree=degree, chunk_lengths=packing.lengths, setup_s=setup,
                public_context_bytes=len(coordinator.public_bytes), trials=trials)
