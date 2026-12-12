"""NR LDPC encoding and decoding chain for one QPSK layer.
py3gpp supplies standard transmitter blocks; NMS and rate recovery are implemented here.

Inspectable NR LDPC link, one layer QPSK, full buffer, no HARQ combining.

py3gpp 0.6.0 supplies standard tables and transmitter building blocks.
The scalar CSR layered NMS decoder and rate recovery are implemented here.
LLR > 0 means bit 0. H is the full matrix BEFORE the first 2*Zc puncture.
"""
from dataclasses import dataclass
from functools import lru_cache
from math import ceil
from operator import index

import numpy as np
from numba import njit
from py3gpp import nrDLSCHInfo, nrCRCEncode, nrCodeBlockSegmentLDPC, nrLDPCEncode
from py3gpp.nrDLSCHInfo import getZarray, getCBSInfo
from py3gpp.nrLDPCEncode import _load_basegraph, _lift_basegraph


def qpsk_modulate(bits):
    """Map each bit pair to the real/imaginary QPSK components, normalized to Es = 1."""
    bits = np.asarray(bits, dtype=float)
    if bits.ndim != 1 or bits.size % 2 or not np.all((bits == 0) | (bits == 1)):
        raise ValueError('QPSK requires an even binary vector')
    return ((1-2*bits[0::2]) + 1j*(1-2*bits[1::2])) / np.sqrt(2)


def noise_variance(ebn0_db, rate):
    """Convert Eb/N0 (dB) to the variance of each real noise component.
    For QPSK with Es=1: sigma^2 = 1/(2*R*Qm*10^(EbN0/10)), Qm=2.

    Variance per REAL noise component; Es=1, Qm=2, R=payload/transmitted bits."""
    if not 0 < rate <= 1:
        raise ValueError('Effective rate must be in (0,1]')
    return 1.0 / (2 * rate * 2 * 10**(ebn0_db/10))


def qpsk_llr(symbols, sigma2):
    """Compute soft information: positive LLR favors bit 0; negative LLR favors bit 1."""
    if not np.isfinite(sigma2) or sigma2 <= 0:
        raise ValueError('Noise variance must be finite and positive')
    out = np.empty(2*len(symbols))
    out[0::2] = np.sqrt(2)*np.real(symbols)/sigma2
    out[1::2] = np.sqrt(2)*np.imag(symbols)/sigma2
    return out


def crc_remainder(bits, kind):
    """Use binary polynomial division to check a sequence that already includes its CRC.

    Independent bitwise polynomial division of the COMPLETE CRC codeword."""
    degree, polynomial = {'16': (16, 0x1021), '24A': (24, 0x864CFB),
                          '24B': (24, 0x800063)}[kind]
    register = 0
    for bit in bits:
        high = register >> (degree-1)
        register = ((register << 1) | int(bit)) & ((1 << degree)-1)
        if high:
            register ^= polynomial
    return register


@lru_cache(maxsize=32)
def parity_matrix(bg, z):
    """Construct the lifted parity-check matrix H in sparse CSR format."""
    ils = next(i for i, values in enumerate(getZarray()) if z in values)
    bm = _load_basegraph(ils, bg)
    return _lift_basegraph(bm, z).astype(np.int32).tocsr()


@njit(cache=True)
def _decode_nms(channel, rowptr, columns, max_iter, alpha, observe=False,
                reference=None, payload_mask=None, trace_check=-1):
    """Decode using layered normalized min-sum, updating one row of H at a time.
    reference only measures diagnostic errors; it never affects updates or stopping."""
    beliefs = channel.copy()
    messages = np.zeros(len(columns))
    history = np.zeros(max_iter+1, dtype=np.int64)
    changes = np.zeros(max_iter+1 if observe else 0, dtype=np.int64)
    errors = np.full(max_iter+1 if observe else 0, -1, dtype=np.int64)
    degree = rowptr[trace_check+1]-rowptr[trace_check] if trace_check >= 0 else 0
    updates = np.zeros((max_iter if trace_check >= 0 else 0, degree, 5))
    hard = beliefs < 0
    if observe and reference is not None and payload_mask is not None:
        errors[0] = np.count_nonzero((hard != reference) & payload_mask)
    for row in range(len(rowptr)-1):
        parity = 0
        for edge in range(rowptr[row], rowptr[row+1]):
            parity ^= int(hard[columns[edge]])
        history[0] += parity
    if history[0] == 0:
        return hard.astype(np.int8), history[:1], 0, changes[:1], errors[:1], updates[:0]
    for iteration in range(1, max_iter+1):
        for row in range(len(rowptr)-1):
            start, end = rowptr[row], rowptr[row+1]
            first, second, minimum_edge = 1e100, 1e100, -1
            total_sign = 1
            for edge in range(start, end):
                # q = L - r_old: remove this check node's previous contribution.
                value = beliefs[columns[edge]] - messages[edge]
                magnitude = abs(value)
                if value < 0:
                    total_sign = -total_sign
                if magnitude < first:
                    second, first, minimum_edge = first, magnitude, edge
                elif magnitude < second:
                    second = magnitude
            for edge in range(start, end):
                variable = columns[edge]
                value = beliefs[variable] - messages[edge]
                sign = -1 if value < 0 else 1
                # Exclude this edge: use the second minimum if this edge holds the first.
                magnitude = second if edge == minimum_edge else first
                message = alpha * total_sign * sign * magnitude
                if row == trace_check:
                    slot = edge-start
                    updates[iteration-1, slot, 0] = beliefs[variable]
                    updates[iteration-1, slot, 1] = messages[edge]
                    updates[iteration-1, slot, 2] = value
                    updates[iteration-1, slot, 3] = message
                    updates[iteration-1, slot, 4] = value + message
                beliefs[variable] = value + message  # L_new = q + r_new (layered update).
                messages[edge] = message
        next_hard = beliefs < 0
        if observe:
            changes[iteration] = np.count_nonzero(next_hard != hard)
            if reference is not None and payload_mask is not None:
                errors[iteration] = np.count_nonzero((next_hard != reference) & payload_mask)
        hard = next_hard
        failures = 0
        for row in range(len(rowptr)-1):
            parity = 0
            for edge in range(rowptr[row], rowptr[row+1]):
                parity ^= int(hard[columns[edge]])
            failures += parity
        history[iteration] = failures
        if failures == 0:
            return (hard.astype(np.int8), history[:iteration+1], iteration,
                    changes[:iteration+1], errors[:iteration+1], updates[:iteration])
    return hard.astype(np.int8), history, max_iter, changes, errors, updates


@dataclass
class Frame:
    """Transmitted data and intermediate vectors for validating the processing chain."""
    payload: np.ndarray
    transport: np.ndarray
    codeblocks: np.ndarray
    punctured: np.ndarray
    full_codeword: np.ndarray
    tx: np.ndarray
    syndromes: list


@dataclass
class DecodeResult:
    """Recovered payload, CRC results, syndrome history, and diagnostic observations."""
    payload: np.ndarray
    codeblocks: np.ndarray
    recovered_llr: np.ndarray
    syndrome_history: list
    iterations: list
    cb_crc_ok: list
    tb_crc_ok: bool
    iteration_stats: list | None = None
    check_traces: list | None = None


class NRLink:
    """Configure the NR chain using payload A, rate, RV, and the iteration limit."""
    def __init__(self, A=10000, rate=449/1024, rv=0, max_iter=20, alpha=.75):
        if not isinstance(A, int) or A < 640:
            raise ValueError('A must be an integer >= 640 for the py3gpp encoder')
        if not 0 < rate < 1:
            raise ValueError('Target rate must be in (0, 1)')
        if rv not in range(4) or not isinstance(max_iter, int) or max_iter < 1 or not 0 < alpha <= 1:
            raise ValueError('Invalid RV, iteration count or alpha')
        self.A, self.rate, self.rv, self.max_iter, self.alpha = A, rate, rv, max_iter, alpha
        info = nrDLSCHInfo(A, float(rate))
        self.info = {k: int(v) if isinstance(v, (np.integer, int)) else v for k, v in info.items()}
        self.cb = getCBSInfo(A + info['L'], info['BGN'])
        self.H = parity_matrix(int(info['BGN']), int(info['Zc']))
        self.G = int(2*ceil(A/rate/2))
        bg, z, N, K, F, C = (int(info[k]) for k in ('BGN', 'Zc', 'N', 'K', 'F', 'C'))
        self.k0 = ([0,17,33,56] if bg == 1 else [0,13,25,43])[rv]*z
        # TS 38.212 5.4.2: circular selection skips NULL; Qm=2 interleaving follows.
        circular = (np.arange(N) + self.k0) % N
        circular = circular[(circular < K-F-2*z) | (circular >= K-2*z)]
        self.indices, self.E = [], []
        for r in range(C):
            E = 2*(self.G//(2*C) + (r >= C-(self.G//2)%C))
            selected = np.resize(circular, E).reshape(2, -1).T.ravel()
            self.indices.append(selected)
            self.E.append(int(E))
        self.metadata = dict(A=A, B=A+int(info['L']), target_rate=rate,
                             effective_rate=A/self.G, BG=bg, C=C, Zc=z, K=K,
                             N=N, N_full=N+2*z, F=F, CRC=info['CRC'],
                             L=int(info['L']), Lcb=int(info['Lcb']), CBZ=int(self.cb['CBZ']),
                             G=self.G, E=self.E, Ncb=N, k0=self.k0, RV=rv,
                             Qm=2, nLayers=1, alpha=alpha, max_iter=max_iter,
                             decoder='custom layered normalized min-sum')

    def encode(self, payload):
        """Payload -> TB CRC -> segmentation/CB CRC -> LDPC -> rate matching."""
        raw = np.asarray(payload)
        if raw.shape != (self.A,) or not np.all((raw == 0) | (raw == 1)):
            raise ValueError(f'Expected {self.A} binary payload bits')
        payload = raw.astype(np.int8)
        transport = nrCRCEncode(payload, self.info['CRC']).ravel().astype(np.int8)
        blocks = nrCodeBlockSegmentLDPC(transport, self.info['BGN'])
        punctured = nrLDPCEncode(blocks, self.info['BGN'], algo='thangaraj').astype(np.int8)
        z = self.metadata['Zc']
        full = np.vstack((blocks[:2*z], punctured)).copy()
        full[full == -1] = 0
        syndromes = [int(np.count_nonzero((self.H @ full[:,r]) % 2)) for r in range(full.shape[1])]
        if any(syndromes):
            raise RuntimeError('Encoder failed full parity-check')
        tx = np.concatenate([punctured[ids, r] for r, ids in enumerate(self.indices)])
        if np.any(tx < 0):
            raise RuntimeError('Rate matching transmitted filler')
        return Frame(payload, transport, blocks, punctured, full, tx, syndromes)

    def recover(self, llr):
        """Restore mother-code LLR positions and accumulate every repeated observation."""
        llr = np.asarray(llr, dtype=float)
        if llr.shape != (self.G,) or not np.all(np.isfinite(llr)):
            raise ValueError(f'Expected {self.G} finite LLR values')
        N, C, K, F, z = (self.metadata[k] for k in ('N', 'C', 'K', 'F', 'Zc'))
        recovered = np.zeros((N, C))
        offset = 0
        for r, ids in enumerate(self.indices):
            np.add.at(recovered[:,r], ids, llr[offset:offset+len(ids)])
            # Known-zero filler uses a large positive LLR; punctured bits have LLR = 0.
            recovered[K-F-2*z:K-2*z, r] = 1000.0
            offset += len(ids)
        return recovered

    def decode(self, llr, *, observe=False, reference_payload=None, trace_check=None):
        """Rate recovery -> decode each code block -> reassemble -> verify CRC.

        Reference bits are diagnostic only; never supplied to message updates/stopping.

                trace_check is a zero-based row of the FULL lifted H, not a base-graph row.
                Captures every visit to that row, without pausing the numerical decoder.
                """
        if trace_check is not None:
            try:
                trace_check = index(trace_check)
            except TypeError as exc:
                raise ValueError('trace_check must be an integer row of H') from exc
            if not 0 <= trace_check < self.H.shape[0]:
                raise ValueError(f'trace_check must be in [0, {self.H.shape[0]-1}]')
        reference = None
        if reference_payload is not None:
            raw = np.asarray(reference_payload)
            if raw.shape != (self.A,) or not np.all((raw == 0) | (raw == 1)):
                raise ValueError(f'Expected {self.A} binary reference payload bits')
            reference = raw.astype(np.int8)
        observe = bool(observe or reference is not None or trace_check is not None)
        recovered = self.recover(llr)
        z, K, C = (self.metadata[k] for k in ('Zc', 'K', 'C'))
        outputs, histories, iterations, stats, traces = [], [], [], [], []
        cbz = self.metadata['CBZ']
        for r in range(C):
            channel = np.concatenate((np.zeros(2*z), recovered[:,r]))
            ref = mask = None
            if reference is not None:
                ref = np.zeros(len(channel), dtype=np.int8)
                mask = np.zeros(len(channel), dtype=np.bool_)
                count = max(0, min(cbz, self.A-r*cbz))
                ref[:count] = reference[r*cbz:r*cbz+count]
                mask[:count] = True  # excludes TB CRC, CB CRC and filler
            hard, history, used, changed, errors, updates = _decode_nms(
                channel, self.H.indptr, self.H.indices, self.max_iter, self.alpha,
                observe, ref, mask, trace_check if trace_check is not None else -1)
            outputs.append(hard[:K])
            histories.append(history.tolist())
            iterations.append(int(used))
            if observe:
                stats.append([dict(iteration=i, unsatisfied_parity=int(weight),
                                   changed_bits=None if i == 0 else int(changed[i]),
                                   payload_errors=int(errors[i]) if reference is not None else None)
                              for i, weight in enumerate(history)])
                visits = []
                if trace_check is not None:
                    neighbors = self.H.indices[self.H.indptr[trace_check]:self.H.indptr[trace_check+1]]
                    for iteration, update in enumerate(updates, 1):
                        q = update[:,2]
                        minima = np.sort(abs(q))
                        visits.append(dict(iteration=iteration, row=trace_check,
                            variable_nodes=neighbors.tolist(), alpha=self.alpha,
                            total_sign=int(np.prod(np.where(q < 0, -1, 1))),
                            min_abs=float(minima[0]), second_min_abs=float(minima[1]),
                            belief_before=update[:,0].tolist(), old_message=update[:,1].tolist(),
                            extrinsic_q=q.tolist(), new_message=update[:,3].tolist(),
                            belief_after=update[:,4].tolist()))
                traces.append(visits)
        blocks = np.stack(outputs, axis=1)
        cbz = self.metadata['CBZ']
        cb_ok = [crc_remainder(blocks[:cbz+24,r], '24B') == 0 for r in range(C)] if C > 1 else [True]
        transport = np.concatenate([blocks[:cbz,r] for r in range(C)])[:self.metadata['B']]
        return DecodeResult(transport[:self.A], blocks, recovered, histories, iterations,
                            cb_ok, crc_remainder(transport, self.info['CRC']) == 0,
                            stats if observe else None, traces if observe else None)
