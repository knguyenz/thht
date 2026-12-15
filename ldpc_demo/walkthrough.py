"""Present actual Demo 2 state as numbered input/operation/output/check events.

Text mode adds Step 0 before NR Steps 1-11. The presenter only reads captured
state; it never updates decoder beliefs or decides when decoding stops.
Keep full arrays in NPZ and concise previews in the terminal.
"""

import numpy as np

from .nr_link import crc_remainder


def bits(values):
    """Format a binary vector as a compact string."""
    return "".join(str(int(x)) for x in values)


def preview(values, limit=16):
    """Format a bounded preview without dumping full numerical vectors."""
    a = np.asarray(values).ravel()

    def scalar(v):
        if isinstance(v, (complex, np.complexfloating)):
            return f"{v.real:+.6f}{v.imag:+.6f}j"
        if isinstance(v, (float, np.floating)):
            return f"{v:.6g}"
        return str(v)

    return (
        "["
        + ", ".join(scalar(v) for v in a[:limit])
        + (" …" if a.size > limit else "")
        + "]"
    )


class Presenter:
    """Collect and optionally print events captured from the real pipeline.

    Args:
        step (bool): Wait for Enter after each numbered event.
        stream: Optional output stream; None records without terminal output.
        read_input: Optional input callback for interactive mode.
    """

    def __init__(self, *, step=False, stream=None, read_input=None):
        """Configure output and optional Enter prompts."""
        self.step = step
        self.stream = stream
        self.read_input = read_input if read_input is not None else input
        self.lines = []

    def line(self, text=""):
        """Append one log line and flush it to the configured stream."""
        self.lines.append(text)
        if self.stream is not None:
            print(text, file=self.stream, flush=True)

    def show(self, event, detail=None):
        """Present input, operation, output, and checks for one event."""
        self.line("\n" + "=" * 76)
        self.line(f"STEP {event['number']} — {event['title']}")
        for key, label in [
            ("input", "Input"),
            ("operation", "Operation"),
            ("output", "Output"),
        ]:
            self.line(f"\n{label}:")
            # Values here are concise descriptions prepared at the pipeline stage;
            # machine-readable dimensions stay in the JSON event alongside them.
            for text in event[key]["display"]:
                self.line("  " + text)
        self.line("\nChecks:")
        for check in event["checks"]:
            self.line(f"  {check['label']}: {'PASS' if check['passed'] else 'FAIL'}")
        if detail:
            detail(self)
        if self.step:
            try:
                self.read_input("[Press Enter to continue] ")
            except EOFError as exc:
                raise RuntimeError(
                    "--step requires an interactive terminal. Omit --step when redirecting stdin."
                ) from exc

    def save(self, path):
        """Save the collected walkthrough as UTF-8 text."""
        path.write_text("\n".join(self.lines) + "\n", encoding="utf-8")


def section(*display, **values):
    """Group display lines with machine-readable intermediate values."""
    return dict(display=list(display), **values)


def check(label, passed):
    """Build a named Boolean validation result."""
    return dict(label=label, passed=bool(passed))


def event(number, title, inputs, operation, outputs, checks):
    """Build one numbered step with input, operation, output, and checks."""
    return dict(
        number=number,
        title=title,
        input=inputs,
        operation=operation,
        output=outputs,
        checks=checks,
    )


def text_payload_event(text, payload, metadata):
    """Explain UTF-8 byte-to-bit conversion using the actual input.

    Args:
        text (str): Original message.
        payload (np.ndarray): Input bits including any application padding.
        metadata (dict): Actual byte, bit, and padding counts.

    Returns:
        dict: Step 0, including a reversible input-conversion check.
    """
    raw = text.encode("utf-8")
    first = text[0]
    first_bytes = first.encode("utf-8")
    hex_example = " ".join(f"{b:02X}" for b in first_bytes)
    bit_example = " ".join(f"{b:08b}" for b in first_bytes)
    recovered = np.packbits(payload[: metadata["text_bits"]]).tobytes().decode("utf-8")
    snippet = repr(text[:100]) + (" ... (preview)" if len(text) > 100 else "")
    return event(
        0,
        "TEXT TO UTF-8 PAYLOAD BITS",
        section(
            "Original text: " + snippet,
            f"Encoding: UTF-8; {len(text)} Unicode characters.",
        ),
        section(
            "Encode the exact text as UTF-8 bytes; expand each byte to 8 bits (MSB first).",
            f"Example: {first!r} → UTF-8 hex {hex_example} → bits {bit_example}.",
            f"Add {metadata['padding_bits']} zero padding bits to meet the 640-bit minimum."
            if metadata["padding_bits"]
            else "No application padding is needed.",
            "Message byte count is known framing metadata; application padding is not LDPC filler.",
        ),
        section(
            f"UTF-8 bytes: {metadata['text_bytes']}; text bits: {metadata['text_bits']}.",
            f"Application padding: {metadata['padding_bits']} bits; NR payload: {len(payload)} bits.",
            f"First 16 bytes (hex): {' '.join(f'{b:02X}' for b in raw[:16])}",
            f"First 32 payload bits: {bits(payload[:32])}",
            text_bytes=metadata["text_bytes"],
            text_bits=metadata["text_bits"],
            padding_bits=metadata["padding_bits"],
            payload_bits=len(payload),
            first_utf8_bytes=list(raw[:16]),
            payload_head_bits=payload[:32].tolist(),
        ),
        [
            check(
                "Convert input payload bits back to UTF-8 text: exact match",
                recovered == text,
            ),
            check(
                "Application padding positions contain only zero",
                bool(np.all(payload[metadata["text_bits"] :] == 0)),
            ),
        ],
    )


def encoder_events(link, frame):
    """Yield NR transmitter Steps 1-7 from real vectors and dimensions."""
    m = link.metadata
    A, B, C, K, F, z, cbz = (m[k] for k in ("A", "B", "C", "K", "F", "Zc", "CBZ"))
    tb_crc = frame.transport[-m["L"] :]
    yield event(
        1,
        "TRANSPORT BLOCK CRC ATTACHMENT",
        section(f"A = {A} payload bits", f"First 16 bits: {bits(frame.payload[:16])}"),
        section(
            f"A {'>' if A > 3824 else '≤'} 3824: select CRC{m['CRC']}, compute the polynomial remainder and append {m['L']} bits."
        ),
        section(
            f"Actual CRC{m['CRC']}: {bits(tb_crc)}",
            f"B = {A} + {m['L']} = {B} bits",
            crc_bits=tb_crc.tolist(),
            B=B,
        ),
        [
            check(
                "Polynomial division of the CRC-attached transport block: remainder = 0",
                crc_remainder(frame.transport, m["CRC"]) == 0,
            )
        ],
    )
    bg2 = (
        A <= 292 or (A <= 3824 and m["target_rate"] <= 0.67) or m["target_rate"] <= 0.25
    )
    yield event(
        2,
        "BASE GRAPH SELECTION",
        section(f"A = {A}; target R = {m['target_rate']:.9f}"),
        section(
            "Select BG2 if A ≤ 292, or (A ≤ 3824 and R ≤ 0.67), or R ≤ 0.25.",
            f"{'A BG2 condition is true' if bg2 else 'All BG2 conditions are false'} → BG{m['BG']}.",
        ),
        section(
            f"BG = {m['BG']}",
            f"Full lifted H: {link.H.shape[0]} × {link.H.shape[1]}",
            BG=m["BG"],
        ),
        [
            check(
                "BG selection agrees with encoder parameters",
                m["BG"] == (2 if bg2 else 1),
            )
        ],
    )
    kcb = 8448 if m["BG"] == 1 else 3840
    cuts = [min(i * cbz, B) for i in range(C + 1)]
    crc_lines = []
    checks = []
    for r in range(C):
        cb_crc = frame.codeblocks[cbz : cbz + m["Lcb"], r]
        if m["Lcb"]:
            zero_pad = cbz - (cuts[r + 1] - cuts[r])
            crc_lines.append(
                f"CB{r + 1}: transport[{cuts[r]}:{cuts[r + 1]}], {cuts[r + 1] - cuts[r]} bits; "
                f"{zero_pad} segmentation padding bits; "
                f"CRC24B = {bits(cb_crc)}"
            )
            checks.append(
                check(
                    f"CB{r + 1} after CRC24B: remainder = 0",
                    crc_remainder(frame.codeblocks[: cbz + m["Lcb"], r], "24B") == 0,
                )
            )
        else:
            crc_lines.append(f"CB{r + 1}: {B} transport bits; no separate CB CRC.")
            checks.append(
                check(
                    "Single code block retains the complete transport block",
                    np.array_equal(frame.codeblocks[:B, r], frame.transport),
                )
            )
    yield event(
        3,
        "CODE BLOCK SEGMENTATION AND CRC",
        section(f"B = {B} {'>' if C > 1 else '≤'} Kcb = {kcb}."),
        section(
            f"C = ceil(B/(Kcb − 24)) = {C}; cut at zero-based indices: {cuts}."
            if C > 1
            else "Segmentation is not required: C = 1; no CB CRC is added.",
            "Each segment has its own CRC24B. Ranges [start:end) exclude end."
            if C > 1
            else "Only the transport-block CRC protects this single code block.",
        ),
        section(
            *crc_lines,
            data_bits_per_cb=cbz,
            cut_positions=cuts,
            cb_crc_bits=[
                frame.codeblocks[cbz : cbz + m["Lcb"], r].tolist() for r in range(C)
            ],
        ),
        checks,
    )
    candidates = sorted(int(v) for v in link.cb["Z"])
    kb = 22 if m["BG"] == 1 else 10
    prior = max(v for v in candidates if v < z)
    kd = cbz + m["Lcb"]
    yield event(
        4,
        "LIFTING SIZE AND FILLER BITS",
        section(f"K′ = {cbz} + {m['Lcb']} = {kd} bits/CB after CRC, before filler."),
        section(
            f"Select the smallest tabulated Zc satisfying {kb} × Zc ≥ {kd}.",
            f"Previous Z = {prior}: {kb * prior} < {kd}; Zc = {z}: {kb * z} ≥ {kd}.",
        ),
        section(
            f"K = {kb} × {z} = {K}; F = {K} − {kd} = {F}.",
            f"Filler in full-codeword[{K - F}:{K}) in each CB, marked NULL=-1 before encoding.",
            information_with_cb_crc=kd,
            filler_range_full=[K - F, K],
            F=F,
            Zc=z,
        ),
        [
            check("Zc is the smallest valid choice", kb * z >= kd and kb * prior < kd),
            check(
                "Correct filler positions and count in every CB",
                all(
                    np.all(frame.codeblocks[K - F :, r] == -1)
                    and np.count_nonzero(frame.codeblocks[:, r] == -1) == F
                    for r in range(C)
                ),
            ),
        ],
    )
    yield event(
        5,
        "QC-LDPC ENCODING",
        section(
            f"Each CB has K = {K} information positions (including CRC and filler)."
        ),
        section(
            "Compute parity; replace filler by bit 0 when checking H.",
            "The library returns punctured codewords; restore the first 2Zc systematic bits to check the full H.",
        ),
        section(
            f"N_full = {m['N_full']}; information [0:{K}); parity [{K}:{m['N_full']}).",
            f"First 16 CB1 information bits: {bits(frame.full_codeword[:16, 0])}",
            f"First 16 CB1 parity bits: {bits(frame.full_codeword[K : K + 16, 0])}",
            f"Encoder syndrome weights: {frame.syndromes}",
        ),
        [check("H @ codeword mod 2 = 0 for every CB", not any(frame.syndromes))],
    )
    yield event(
        6,
        "PUNCTURING THE FIRST 2Zc BITS",
        section(f"N_full = {m['N_full']} bits/CB"),
        section(
            f"Remove full-codeword[0:{2 * z}), a total of {2 * z} leading systematic positions.",
            "Remaining NULL filler positions will be skipped during rate matching.",
        ),
        section(
            f"N = {m['N_full']} − {2 * z} = {m['N']} bits/CB.",
            f"punctured[0] corresponds to full-codeword[{2 * z}].",
        ),
        [
            check(
                "All non-NULL bits match the full codeword after the first 2Zc positions",
                np.array_equal(
                    frame.punctured[frame.punctured >= 0],
                    frame.full_codeword[2 * z :][frame.punctured >= 0],
                ),
            )
        ],
    )
    yield event(
        7,
        "RATE MATCHING AND BIT INTERLEAVING",
        section(f"Circular buffer Ncb = {m['Ncb']}; RV = {m['RV']}; Qm = 2."),
        section(
            f"k0 = {m['k0']}; circular selection, skip NULL, repeat as needed, then QPSK bit interleaving.",
            f"G = 2 × ceil(A/(2R)) = {m['G']}; E per CB = {m['E']}.",
        ),
        section(
            f"First 16 selected CB1 indices (after interleaving, punctured coordinates): {preview(link.indices[0])}",
            f"Map to full H coordinates: {preview(link.indices[0] + 2 * z)}",
            f"First 16 transmitted bits: {bits(frame.tx[:16])}",
            selected_indices_head=[x[:16].tolist() for x in link.indices],
            E=m["E"],
            RV=m["RV"],
            k0=m["k0"],
        ),
        [
            check(
                "Total transmitted length = sum(E) = G",
                len(frame.tx) == sum(m["E"]) == m["G"],
            ),
            check("No NULL filler bits transmitted", np.all(frame.tx >= 0)),
        ],
    )


def channel_event(frame, symbols, noise, received, sigma2, ebn0, rate):
    """Describe actual QPSK symbols, noise variance, and received samples."""
    lines = []
    for i in range(min(8, len(symbols))):
        lines.append(
            f"{bits(frame.tx[2 * i : 2 * i + 2])} → s={preview([symbols[i]])} "
            f"+ n={preview([noise[i]])} → y={preview([received[i]])}"
        )
    return event(
        8,
        "QPSK MODULATION AND AWGN",
        section(
            f"{len(frame.tx)} transmitted bits, Es=1, effective R={rate:.9f}, Eb/N0={ebn0:g} dB."
        ),
        section(
            "s = ((1−2b0) + j(1−2b1))/sqrt(2).",
            f"σ² per real component = 1/(2 R Qm 10^(Eb/N0/10)) = {sigma2:.9f}.",
            "Generate independent real/imaginary Gaussian noise with variance sigma^2 each. Eight sample symbols:",
        ),
        section(*lines, sigma2=sigma2),
        [
            check(
                "Every QPSK symbol has unit energy", np.allclose(abs(symbols) ** 2, 1)
            ),
            check(
                "y = s + n over the full vector", np.allclose(received, symbols + noise)
            ),
        ],
    )


def recovery_event(link, llr, recovered):
    """Describe LLRs, punctured zeros, and known-zero filler reliability."""
    m = link.metadata
    z = m["Zc"]
    K = m["K"]
    F = m["F"]
    full = np.vstack((np.zeros((2 * z, m["C"])), recovered))
    return event(
        9,
        "LLR CALCULATION AND RATE RECOVERY",
        section(
            f"{len(llr) // 2} complex received symbols; sigma^2 is known in this simulation."
        ),
        section(
            "L(b0) = sqrt(2) Re(y)/σ²; L(b1) = sqrt(2) Im(y)/σ². L>0 decides bit 0.",
            "Invert rate matching/interleaving using the same indices; add LLRs for repeated bits.",
            "Unobserved positions: LLR=0; known-zero filler: LLR=+1000.",
        ),
        section(
            f"First 16 LLRs: {preview(llr)}",
            f"LLR punctured full[0:{2 * z}) = {preview(full[:16, 0])}",
            f"LLR filler full[{K - F}:{K}) = {preview(full[K - F : K - F + 16, 0])}",
            llr_head=llr[:16].tolist(),
            punctured_range_full=[0, 2 * z],
            filler_llr=1000.0,
        ),
        [
            check("Punctured bits have LLR = 0", np.all(full[: 2 * z] == 0)),
            check("Filler has LLR = +1000", np.all(full[K - F : K] == 1000)),
        ],
    )


def decoding_event(link, result):
    """Describe the NMS settings and measured iteration outcomes."""
    checks = [
        check(f"CB{r + 1}: final syndrome is zero", h[-1] == 0)
        for r, h in enumerate(result.syndrome_history)
    ]
    return event(
        10,
        "LAYERED NORMALIZED MIN-SUM DECODING",
        section(
            f"Full H: {link.H.shape}; alpha={link.alpha}; max_iter={link.max_iter}."
        ),
        section(
            "Each row: q = L_old - r_old; compute edge-excluded min-sum; L_new = q + r_new.",
            "Each row immediately uses LLRs updated by preceding rows in the same iteration.",
            "Stop only on zero syndrome or the iteration limit; never use the original payload.",
        ),
        section(
            f"Iterations used: {result.iterations}",
            "The tables preserve actual per-iteration measurements, including increases in error counts.",
        ),
        checks,
    )


def decoder_detail(result, *, has_cb_crc=None):
    """Return a callback that explains actual per-row NMS updates.

    Args:
        result (DecodeResult): Captured iteration statistics and edge updates.
        has_cb_crc (bool | None): Whether a separate CB CRC exists.

    Returns:
        callable: Function accepting a Presenter; no decoder state is changed.
    """
    if has_cb_crc is None:
        has_cb_crc = len(result.cb_crc_ok) > 1

    def display(p):
        p.line(
            "\nPayload errors* are simulation observations only; never used for decoding or stopping."
        )
        p.line(
            "Changed bits: counted over the entire full CB codeword; row/bit indices are zero-based."
        )
        for r, rows in enumerate(result.iteration_stats):
            p.line(f"\nCode block {r + 1}")
            p.line(
                "Iter | Unsatisfied checks | Changed from previous iter | Payload errors*"
            )
            p.line("-----|------------------|--------------------------|-------------")
            for row in rows:
                changed = (
                    "—" if row["changed_bits"] is None else str(row["changed_bits"])
                )
                error = (
                    "—" if row["payload_errors"] is None else str(row["payload_errors"])
                )
                p.line(
                    f"{row['iteration']:4} | {row['unsatisfied_parity']:16} | {changed:>24} | {error:>12}"
                )
            reason = (
                "zero syndrome"
                if rows[-1]["unsatisfied_parity"] == 0
                else "iteration limit reached"
            )
            crc_status = (
                ("PASS" if result.cb_crc_ok[r] else "FAIL")
                if has_cb_crc
                else "not applicable (no CB CRC)"
            )
            p.line(f"Stopped: {reason}. Code block CRC: {crc_status}.")
        if not result.check_traces or not result.check_traces[0]:
            p.line(
                "\nNo selected-node updates (--trace-check disabled, or decoding stopped at iteration 0)."
            )
            return
        visits = result.check_traces[0]
        # Row 0 sees two punctured bits at the first visit, so its old messages
        # may remain zero even at visit 2. Show the first actual nonzero stored
        # message later, without inventing a more interesting first iteration.
        selected = [visits[0]]
        later = next((v for v in visits[1:] if np.any(v["old_message"])), None)
        if later is None and len(visits) > 1:
            later = visits[1]
        if later is not None:
            selected.append(later)
        for visit in selected:
            q = np.array(visit["extrinsic_q"])
            old = visit["old_message"]
            new = visit["new_message"]
            p.line(
                f"\nDECODING CB1 - ITERATION {visit['iteration']} — CHECK NODE {visit['row']}"
            )
            p.line(f"  Connected variable bits: {preview(visit['variable_nodes'])}")
            p.line(f"  L_old: {preview(visit['belief_before'])}")
            p.line(f"  r_old: {preview(old)}")
            p.line(f"  q = L_old - r_old: {preview(q)}")
            p.line(
                f"  Sign product = {visit['total_sign']}; min1 = {visit['min_abs']:.9g}; "
                f"min2 = {visit['second_min_abs']:.9g}; alpha = {visit['alpha']}."
            )
            # Pick an informative outgoing edge, but preserve the actual row.
            edge = int(np.argmax(np.abs(old if np.any(old) else new)))
            others = np.delete(q, edge)
            sgn = int(np.prod(np.where(others < 0, -1, 1)))
            minimum = float(min(abs(others)))
            before = visit["belief_before"][edge]
            after = visit["belief_after"][edge]
            p.line(
                f"  Message to bit n = {visit['variable_nodes'][edge]} (exclude q[{edge}]):"
            )
            p.line(
                f"    q[{edge}] = {q[edge]:.9g}; compute sign product and minimum over all other edges, including those not displayed."
            )
            p.line(
                "    r_new = alpha × remaining sign product × minimum remaining magnitude"
            )
            p.line(
                f"          = {visit['alpha']} × {sgn} × {minimum:.9g} = {new[edge]:.9g}"
            )
            p.line(f"    Old LLR              = {before:.9g}")
            p.line(f"    Subtract old message   = {old[edge]:.9g}")
            p.line(f"    Add new message = {new[edge]:.9g}")
            p.line(
                f"    New LLR = {before:.9g} − ({old[edge]:.9g}) + ({new[edge]:.9g}) = {after:.9g}"
            )
            p.line(
                f"    Temporary hard decision = {int(after < 0)} (LLR=0 selects bit 0)."
            )
            if not np.any(new):
                p.line(
                    "    All outgoing messages in this row are zero: zero input reliabilities remain; this is the actual result."
                )
        p.line(
            "  Other rows run normally. All edges/visits of the selected row are saved in JSON."
        )

    return display


def final_event(link, frame, clean, noisy):
    """Describe CRC checks, block reassembly, and actual payload errors."""
    checks = (
        [check(f"Noiseless CB{r + 1}: CRC", ok) for r, ok in enumerate(clean.cb_crc_ok)]
        if link.metadata["C"] > 1
        else []
    )
    checks += [
        check("Noiseless: TB CRC", clean.tb_crc_ok),
        check(
            "Noiseless: payload recovered exactly",
            np.array_equal(clean.payload, frame.payload),
        ),
    ]
    if link.metadata["C"] > 1:
        checks += [
            check(f"Noisy CB{r + 1}: CRC", ok) for r, ok in enumerate(noisy.cb_crc_ok)
        ]
    checks += [
        check("Noisy: TB CRC", noisy.tb_crc_ok),
        check(
            "Noisy: payload recovered exactly",
            np.array_equal(noisy.payload, frame.payload),
        ),
    ]
    return event(
        11,
        "FINAL CRC AND PAYLOAD CHECKS",
        section("Information blocks after NMS."),
        section(
            "Remove filler, check CRC24B, remove CB CRCs and concatenate in order."
            if link.metadata["C"] > 1
            else "Remove filler; no separate CB CRC or concatenation is required.",
            f"Retain B={link.metadata['B']} transport bits, check TB CRC and retain A={link.A} payload bits.",
        ),
        section(
            f"First 16 transmitted payload bits: {bits(frame.payload[:16])}",
            f"First 16 noisy decoded payload bits: {bits(noisy.payload[:16])}",
            f"Payload bit errors: {np.count_nonzero(noisy.payload != frame.payload)} / {link.A}.",
            "Low-SNR failures are retained; convergence traces are never edited.",
        ),
        checks,
    )
