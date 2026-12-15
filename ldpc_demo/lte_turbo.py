"""LTE Turbo code-block baseline for Demo 1.

Two recursive systematic convolutional (RSC) encoders use QPP interleaving.
The receiver exchanges extrinsic LLRs through six max-log-MAP iterations by
default. This baseline uses full-buffer RV0 and does not append a CRC.
References: TS 36.212, Sections 5.1.3.2 and 5.1.4.1.
"""

from math import ceil
from operator import index

import numpy as np
from numba import njit

_BLOCK_BITS = 1024
_TRANSMITTED_BITS = 2048
_TAIL_STEPS = 3
_STREAMS = 3
_QPP_F1, _QPP_F2 = 31, 64
# TS 36.212 Table 5.1.3-3, entries 92, 124 and 156. Deliberately
# restrict the API to the block lengths verified in this experiment.
SUPPORTED_PAYLOADS = (1024, 2048, 4096)
_SUBBLOCK_COLUMNS = np.array(
    [
        0,
        16,
        8,
        24,
        4,
        20,
        12,
        28,
        2,
        18,
        10,
        26,
        6,
        22,
        14,
        30,
        1,
        17,
        9,
        25,
        5,
        21,
        13,
        29,
        3,
        19,
        11,
        27,
        7,
        23,
        15,
        31,
    ]
)


def _build_trellis():
    """Build transitions and parity for the eight-state RSC encoder.

    Returns:
        tuple: Next-state table, parity table, and zero-termination inputs.

    Notes:
        States store delayed recursive bits D, D^2, and D^3, from MSB to LSB.
    """
    next_state = np.empty((8, 2), dtype=np.int64)
    parity = np.empty((8, 2), dtype=np.uint8)
    tail_input = np.empty(8, dtype=np.uint8)
    for state in range(8):
        memory_1 = (state >> 2) & 1
        memory_2 = (state >> 1) & 1
        memory_3 = state & 1
        feedback = memory_2 ^ memory_3  # g0(D) = 1 + D² + D³
        tail_input[state] = feedback  # Force the next recursive bit to zero.
        for systematic_bit in range(2):
            recursive_bit = systematic_bit ^ feedback
            parity[state, systematic_bit] = recursive_bit ^ memory_1 ^ memory_3
            next_state[state, systematic_bit] = (recursive_bit << 2) | (state >> 1)
    return next_state, parity, tail_input


_NEXT_STATE, _PARITY_BIT, _TAIL_INPUT = _build_trellis()
_PARITY_SIGN = 1.0 - 2.0 * _PARITY_BIT


@njit(cache=True)
def _encode_constituent(bits):
    """Encode one RSC stream and append zero-termination tail bits.

    Args:
        bits (np.ndarray): Binary input sequence.

    Returns:
        tuple: Parity bits and the systematic/parity tail-bit pairs.
    """
    parity = np.empty(bits.size, dtype=np.uint8)
    tail = np.empty(2 * _TAIL_STEPS, dtype=np.uint8)
    state = 0
    for position, bit in enumerate(bits):
        parity[position] = _PARITY_BIT[state, bit]
        state = _NEXT_STATE[state, bit]

    for step in range(_TAIL_STEPS):
        bit = _TAIL_INPUT[state]
        tail[2 * step] = bit
        tail[2 * step + 1] = _PARITY_BIT[state, bit]
        state = _NEXT_STATE[state, bit]
    return parity, tail


def _rate_matching_indices(A=_BLOCK_BITS, E=_TRANSMITTED_BITS):
    """Select mother-code indices using full-buffer LTE RV0 ordering.

    Args:
        A (int): Payload length before the tail bits.
        E (int): Required number of transmitted bits.

    Returns:
        np.ndarray: Flattened stream indices, with NULL padding skipped.
    """
    columns = _SUBBLOCK_COLUMNS.size
    stream_length = A + 4
    rows = (stream_length + columns - 1) // columns
    subblock_size = rows * columns
    padded_streams = np.full((subblock_size, _STREAMS), -1, dtype=np.int64)
    padded_streams[-stream_length:] = np.arange(stream_length * _STREAMS).reshape(
        stream_length, _STREAMS
    )

    # The first two streams use column-major readout after column permutation.
    # The third advances each read index by one in the padded stream.
    read_indices = (_SUBBLOCK_COLUMNS[:, None] + columns * np.arange(rows)).ravel()
    circular_buffer = np.empty(_STREAMS * subblock_size, dtype=np.int64)
    circular_buffer[:subblock_size] = padded_streams[read_indices, 0]
    circular_buffer[subblock_size::2] = padded_streams[read_indices, 1]
    circular_buffer[subblock_size + 1 :: 2] = padded_streams[
        (read_indices + 1) % subblock_size, 2
    ]

    start_index = 2 * rows  # RV0 in §5.1.4.1.2.
    read_order = np.roll(circular_buffer, -start_index)
    return np.resize(read_order[read_order >= 0], E)


@njit(cache=True)
def _max_log_map(systematic_llr, parity_llr, apriori_llr):
    """Compute constituent posterior LLRs by forward/backward recursion.

    Args:
        systematic_llr (np.ndarray): Systematic channel observations.
        parity_llr (np.ndarray): Parity channel observations.
        apriori_llr (np.ndarray): Extrinsic information from the other decoder.

    Returns:
        np.ndarray: Posterior log(P(bit=0)/P(bit=1)) for the terminated trellis.
    """
    size = systematic_llr.size
    systematic_metric = 0.5 * (systematic_llr + apriori_llr)
    parity_metric = 0.5 * parity_llr

    alpha = np.full((size + 1, 8), -np.inf)
    alpha[0, 0] = 0.0
    for time in range(size):
        for state in range(8):
            for bit in range(2):
                next_state = _NEXT_STATE[state, bit]
                branch = (1 - 2 * bit) * systematic_metric[time] + _PARITY_SIGN[
                    state, bit
                ] * parity_metric[time]
                candidate = alpha[time, state] + branch
                alpha[time + 1, next_state] = max(
                    alpha[time + 1, next_state], candidate
                )
        alpha[time + 1] -= np.max(alpha[time + 1])

    posterior = np.empty(size)
    beta_next = np.full(8, -np.inf)
    beta_next[0] = 0.0
    beta = np.empty(8)
    best = np.empty(2)
    for time in range(size - 1, -1, -1):
        best[:] = -np.inf
        for state in range(8):
            beta[state] = -np.inf
            for bit in range(2):
                next_state = _NEXT_STATE[state, bit]
                branch = (1 - 2 * bit) * systematic_metric[time] + _PARITY_SIGN[
                    state, bit
                ] * parity_metric[time]
                suffix = branch + beta_next[next_state]
                beta[state] = max(beta[state], suffix)
                best[bit] = max(best[bit], alpha[time, state] + suffix)
        posterior[time] = best[0] - best[1]
        beta -= np.max(beta)
        beta, beta_next = beta_next, beta
    return posterior


class LTETurbo:
    """LTE Turbo block with QPP interleaving and iterative soft decoding.

    Args:
        A (int): Verified payload size: 1024, 2048, or 4096 bits.
        iterations (int): Number of max-log-MAP exchanges.
        rate (float): Target payload rate A/E, excluding any external CRC.
    """

    def __init__(self, A: int = _BLOCK_BITS, iterations: int = 6, *, rate: float = 0.5):
        """Validate settings and precompute QPP and transmit-selection indices."""
        try:
            A = index(A)
        except TypeError as exc:
            raise ValueError("Payload length must be an integer") from exc
        if A not in SUPPORTED_PAYLOADS:
            raise ValueError(f"Only payload lengths {SUPPORTED_PAYLOADS} are supported")
        if not np.isfinite(rate) or not 0 < rate < 1:
            raise ValueError("Target rate must be finite and in (0, 1)")
        if not isinstance(iterations, (int, np.integer)) or iterations < 1:
            raise ValueError("iterations must be a positive integer")
        self.A = A
        self.E = int(2 * ceil(A / (2 * rate)))
        self.rate = rate
        self._stream_length = A + 4
        self.iterations = int(iterations)
        positions = np.arange(self.A)
        self._interleaver = (_QPP_F1 * positions + _QPP_F2 * positions**2) % self.A
        self._tx_indices = _rate_matching_indices(self.A, self.E)

    @property
    def metadata(self) -> dict:
        """Return the encoder dimensions and decoder settings used in the run."""
        return {
            "code": "LTE Turbo",
            "A": self.A,
            "K": self.A,
            "E": self.E,
            "rv": 0,
            "effective_rate": self.A / self.E,
            "target_rate": self.rate,
            "crc_bits": 0,
            "qpp_f1": _QPP_F1,
            "qpp_f2": _QPP_F2,
            "mother_code_bits": self._stream_length * _STREAMS,
            "stream_length": self._stream_length,
            "subblock_rows": (self._stream_length + 31) // 32,
            "Ncb": 3 * 32 * ((self._stream_length + 31) // 32),
            "k0": 2 * ((self._stream_length + 31) // 32),
            "decoder": "max-log-MAP",
            "iterations": self.iterations,
        }

    def _encode_streams(self, payload: np.ndarray) -> np.ndarray:
        """Generate the systematic/parity streams including LTE tail ordering."""
        parity_1, tail_1 = _encode_constituent(payload)
        parity_2, tail_2 = _encode_constituent(payload[self._interleaver])
        streams = np.empty((self._stream_length, _STREAMS), dtype=np.uint8)
        streams[: self.A, 0] = payload
        streams[: self.A, 1] = parity_1
        streams[: self.A, 2] = parity_2
        # LTE maps each six-bit constituent tail into two rows of the three streams.
        streams[self.A :] = np.concatenate((tail_1, tail_2)).reshape(-1, _STREAMS)
        return streams

    def encode(self, payload: np.ndarray) -> np.ndarray:
        """Encode both RSC branches and select E transmitted bits.

        Args:
            payload (np.ndarray): Exactly A binary bits.

        Returns:
            np.ndarray: Rate-matched Turbo codeword of length E.
        """
        bits = np.asarray(payload)
        if bits.shape != (self.A,) or not np.all((bits == 0) | (bits == 1)):
            raise ValueError(f"payload must contain {self.A} binary values")
        streams = self._encode_streams(bits.astype(np.uint8, copy=False))
        return streams.ravel()[self._tx_indices]

    def decode(self, llr: np.ndarray) -> tuple[np.ndarray, int]:
        """Recover mother-code LLRs and exchange extrinsic information.

        Args:
            llr (np.ndarray): E finite channel LLRs in transmit order.

        Returns:
            tuple: Decoded payload bits and the configured iteration count.
        """
        if np.iscomplexobj(llr):
            raise ValueError(f"llr must contain {self.E} finite real values")
        received = np.asarray(llr, dtype=np.float64)
        if received.shape != (self.E,) or not np.all(np.isfinite(received)):
            raise ValueError(f"llr must contain {self.E} finite real values")

        # Max-log path metrics are homogeneous in the LLRs. Rescale extreme
        # values to leave room for metric accumulation and half-LLR branches.
        peak = np.max(np.abs(received))
        if peak > 1e100 or 0.0 < peak < 1e-100:
            received = received / peak

        # Repeated transmissions add independent LLRs. Unsent bits are erasures.
        soft_codeword = np.zeros(self._stream_length * _STREAMS)
        np.add.at(soft_codeword, self._tx_indices, received)
        streams = soft_codeword.reshape(self._stream_length, _STREAMS)
        body = streams[: self.A]
        tail_1, tail_2 = streams[self.A :].reshape(2, 2 * _TAIL_STEPS)
        systematic_1 = np.concatenate((body[:, 0], tail_1[::2]))
        parity_1 = np.concatenate((body[:, 1], tail_1[1::2]))
        systematic_2 = np.concatenate((body[self._interleaver, 0], tail_2[::2]))
        parity_2 = np.concatenate((body[:, 2], tail_2[1::2]))

        apriori_1 = np.zeros(self.A + _TAIL_STEPS)
        apriori_2 = np.zeros_like(apriori_1)
        for _ in range(self.iterations):
            posterior_1 = _max_log_map(systematic_1, parity_1, apriori_1)
            extrinsic_1 = posterior_1 - systematic_1 - apriori_1
            apriori_2[: self.A] = extrinsic_1[self._interleaver]

            posterior_2 = _max_log_map(systematic_2, parity_2, apriori_2)
            extrinsic_2 = posterior_2 - systematic_2 - apriori_2
            apriori_1[self._interleaver] = extrinsic_2[: self.A]

        decoded = np.empty(self.A, dtype=np.uint8)
        decoded[self._interleaver] = posterior_2[: self.A] < 0.0
        return decoded, self.iterations
