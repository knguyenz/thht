"""Reproducible experiments. Raw per-frame measurements precede every plot."""
import csv
import hashlib
import json
import platform
import sys
from datetime import datetime, timezone
from importlib.metadata import version
from operator import index
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.stats import beta
from nr_link import NRLink, noise_variance, qpsk_modulate, qpsk_llr


_DEMO1_SCHEMES = ("LDPC", "LTE Turbo", "Uncoded")
DEFAULT_EBN0 = tuple(i/4 for i in range(9))
_FRAME_FIELDS = {
    "ebn0_db": float, "frame": int, "scheme": str, "bit_errors": int,
    "decode_seconds": float, "encode_seconds": float, "iterations": int,
    "sigma2": float, "effective_rate": float,
}


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    temporary.replace(path)


def write_csv(path, rows, fieldnames=None):
    if fieldnames is None:
        fieldnames = list(rows[0])
    path = Path(path)
    temporary = path.with_suffix(path.suffix+'.tmp')
    with temporary.open('w', newline='', encoding='utf-8-sig') as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def manifest():
    root = Path(__file__).parent
    return dict(timestamp_utc=datetime.now(timezone.utc).isoformat(), python=sys.version,
                platform=platform.platform(), processor=platform.processor(),
                packages={p: version(p) for p in ('numpy','scipy','py3gpp','numba','matplotlib')},
                source_sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in root.glob('*.py')},
                timing='Warm CPU implementation; excludes first Numba compilation. Not hardware 5G throughput.',
                scope='AWGN link simulation, QPSK, one layer, full circular buffer, no gNB/core/USRP/HARQ combining.')


def channel(bits, ebn0, rate, standard_noise):
    sigma2 = noise_variance(ebn0, rate)
    symbols = qpsk_modulate(bits)
    noise = standard_noise[:len(symbols)]
    rx = symbols + np.sqrt(sigma2)*(noise[:,0] + 1j*noise[:,1])
    return qpsk_llr(rx, sigma2), sigma2


def _case_summary(frame, result, llr, sigma2):
    return dict(payload_match=bool(np.array_equal(frame.payload, result.payload)),
                payload_bit_errors=int(np.count_nonzero(frame.payload != result.payload)),
                transmitted_bit_hard_errors=int(np.count_nonzero((llr < 0) != frame.tx)),
                tb_crc_ok=bool(result.tb_crc_ok), cb_crc_ok=[bool(x) for x in result.cb_crc_ok],
                iterations=result.iterations, syndrome_history=result.syndrome_history,
                iteration_stats=result.iteration_stats, check_traces=result.check_traces,
                noise_variance_per_real_component=sigma2,
                llr_head=llr[:16].tolist(), payload_rx_head=result.payload[:48].tolist())


def demo2(output, ebn0=2., seed=20261126, plot=True, *, trace_check=None, presenter=None):
    from demo2_walkthrough import (Presenter, encoder_events, channel_event, recovery_event,
                                   decoding_event, decoder_detail, final_event)
    try:
        seed = index(seed)
        if trace_check is not None:
            trace_check = index(trace_check)
    except TypeError as exc:
        raise ValueError('seed and trace_check must be integers') from exc
    if seed < 0 or not np.isfinite(ebn0):
        raise ValueError('seed must be nonnegative; Eb/N0 must be finite')
    link = NRLink(10000, 449/1024, max_iter=30)
    if trace_check is not None and not 0 <= trace_check < link.H.shape[0]:
        raise ValueError(f'trace_check must be in [0, {link.H.shape[0]-1}]')
    # Reject numerically unrepresentable noise before creating any output.
    try:
        sigma2 = noise_variance(ebn0, link.metadata['effective_rate'])
    except (OverflowError, ZeroDivisionError) as exc:
        raise ValueError('Eb/N0 gives an unrepresentable noise variance') from exc
    if not np.isfinite(sigma2) or sigma2 <= 0:
        raise ValueError('Eb/N0 gives an unrepresentable noise variance')
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    presenter = presenter if presenter is not None else Presenter()
    steps = []
    def show(value, detail=None):
        steps.append(value)
        presenter.show(value, detail)
    rng = np.random.default_rng(seed)
    frame = link.encode(rng.integers(0,2,10000))
    for value in encoder_events(link, frame):
        show(value)
    noiseless_llr = 30*(1.0-2.0*frame.tx)
    symbols = qpsk_modulate(frame.tx)
    standard_noise = rng.normal(size=(len(frame.tx)//2,2))
    noise = np.sqrt(sigma2)*(standard_noise[:,0]+1j*standard_noise[:,1])
    received = symbols+noise
    show(channel_event(frame, symbols, noise, received, sigma2, ebn0, link.metadata['effective_rate']))
    llr = qpsk_llr(received, sigma2)
    recovered = link.recover(llr)
    show(recovery_event(link, llr, recovered))
    clean = link.decode(noiseless_llr, observe=True, reference_payload=frame.payload)
    noisy = link.decode(llr, observe=True, reference_payload=frame.payload, trace_check=trace_check)
    show(decoding_event(link, noisy), decoder_detail(noisy))
    show(final_event(link, frame, clean, noisy))
    trace = dict(parameters=link.metadata, seed=seed, ebn0_db=ebn0, steps=steps,
                 trace_check=trace_check, index_convention='zero-based; ranges [start,end)',
                 observation_only='Payload-error counters use the known simulation payload only for logging; '
                                  'stopping uses syndrome or max_iter, never the reference payload.',
                 encoder_syndrome_weights=frame.syndromes,
                 payload_tx_head=frame.payload[:48].tolist(), transport_head=frame.transport[:48].tolist(),
                 tb_crc_bits=frame.transport[-link.metadata['L']:].tolist(),
                 codeword_head_before_puncture=frame.full_codeword[:48,0].tolist(),
                 rate_matched_head=frame.tx[:48].tolist(),
                 noiseless=_case_summary(frame, clean, noiseless_llr, 0.),
                 noisy=_case_summary(frame, noisy, llr, sigma2), environment=manifest())
    write_json(output/'demo2_trace.json', trace)
    np.savez_compressed(output/'demo2_vectors.npz', payload=frame.payload, transport=frame.transport,
                        codeblocks=frame.codeblocks, full_codeword=frame.full_codeword,
                        punctured_codeword=frame.punctured, tx=frame.tx, received_llr=llr,
                        recovered_llr=noisy.recovered_llr, decoded_codeblocks=noisy.codeblocks,
                        decoded_payload=noisy.payload, decoded_payload_clean=clean.payload,
                        decoded_codeblocks_clean=clean.codeblocks, noiseless_llr=noiseless_llr,
                        tx_symbols=symbols, noise_symbols=noise, rx_symbols=received,
                        standard_noise=standard_noise, selected_indices=np.stack(link.indices),
                        decoder_channel=np.vstack((np.zeros((2*link.metadata['Zc'],link.metadata['C'])),
                                                    noisy.recovered_llr)),
                        H_indptr=link.H.indptr, H_indices=link.H.indices, H_shape=link.H.shape)
    rows = [dict(case=name, code_block=r+1, **row)
            for name,result in [('noiseless',clean),('noisy',noisy)]
            for r,history in enumerate(result.iteration_stats) for row in history]
    write_csv(output/'demo2_iteration_stats.csv', rows)
    presenter.save(output/'demo2_walkthrough.txt')
    if plot:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(10,5))
        ax.spy(link.H, markersize=.15, color='#174e73')
        ax.set_title(f'Full NR LDPC H: BG{link.metadata["BG"]}, Zc={link.metadata["Zc"]}, BEFORE puncturing')
        ax.set_xlabel('Variable node / codeword bit')
        ax.set_ylabel('Parity-check equation')
        fig.tight_layout()
        fig.savefig(output/'demo2_H.png', dpi=170)
        plt.close(fig)
        fig, ax = plt.subplots(figsize=(9,4.5))
        for r, history in enumerate(noisy.syndrome_history):
            ax.plot(range(len(history)), history, 'o-', label=f'Code block {r+1}')
        ax.set(xlabel='Iteration (0 = channel hard decision)', ylabel='Unsatisfied parity checks',
               title=f'Layered NMS trace, alpha=0.75, Eb/N0={ebn0:g} dB')
        ax.grid(alpha=.25)
        ax.legend()
        fig.tight_layout()
        fig.savefig(output/'demo2_iterations.png', dpi=170)
        plt.close(fig)
    return trace


def block_statistics(records, A):
    n = len(records)
    errors = sum(int(x['bit_errors']) > 0 for x in records)
    low = float(beta.ppf(.025, errors, n-errors+1)) if errors else 0.
    high = float(beta.ppf(.975, errors+1, n-errors)) if errors < n else 1.
    return dict(blocks=n, block_errors=errors, bit_errors=sum(int(x['bit_errors']) for x in records),
                bler=errors/n, ber=sum(int(x['bit_errors']) for x in records)/(n*A),
                bler_ci95_low=low, bler_ci95_high=high,
                zero_error_upper95=1-.05**(1/n) if not errors else None,
                mean_decode_seconds=float(np.mean([x['decode_seconds'] for x in records])),
                mean_iterations=float(np.mean([x['iterations'] for x in records])))


def _read_demo1_frames(path, ebn0_values, max_blocks):
    """Validate a checkpoint as an ordered prefix of complete paired frames."""
    try:
        with path.open(encoding='utf-8-sig', newline='') as stream:
            reader = csv.DictReader(stream, strict=True)
            if reader.fieldnames != list(_FRAME_FIELDS):
                raise ValueError('Unexpected frame columns')
            rows = [{name: cast(row[name]) for name, cast in _FRAME_FIELDS.items()}
                    for row in reader]
    except (ValueError, TypeError, csv.Error) as exc:
        raise ValueError('Invalid Demo 1 frame checkpoint') from exc

    scheme_count = len(_DEMO1_SCHEMES)
    if len(rows) % scheme_count:
        raise ValueError('Demo 1 checkpoint has an incomplete paired frame')
    for position, row in enumerate(rows):
        point, offset = divmod(position, max_blocks * scheme_count)
        frame, scheme = divmod(offset, scheme_count)
        if (point >= len(ebn0_values) or row['ebn0_db'] != ebn0_values[point]
                or row['frame'] != frame or row['scheme'] != _DEMO1_SCHEMES[scheme]):
            raise ValueError('Demo 1 checkpoint does not match the planned frame order')
    return rows


def demo1(output, ebn0_values=DEFAULT_EBN0, max_blocks=100, min_errors=30,
          seed=20261126, resume=False, *, payload_bits=1024, rate=.5):
    from lte_turbo import LTETurbo

    try:
        ebn0_values = [float(value) for value in ebn0_values]
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError('SNR points must be a non-empty sequence of distinct finite values') from exc
    if (not ebn0_values or not np.all(np.isfinite(ebn0_values))
            or len(set(ebn0_values)) != len(ebn0_values)):
        raise ValueError('SNR points must be a non-empty sequence of distinct finite values')
    try:
        max_blocks, min_errors, seed = index(max_blocks), index(min_errors), index(seed)
    except TypeError as exc:
        raise ValueError('max_blocks, min_errors and seed must be integers') from exc
    if max_blocks < 1 or min_errors < 1 or seed < 0:
        raise ValueError('max_blocks and min_errors must be positive, seed nonnegative')

    output = Path(output)
    turbo = LTETurbo(A=payload_bits, iterations=6, rate=rate)
    A = turbo.A
    ldpc = NRLink(A, rate, max_iter=20)
    if ldpc.G != turbo.E:
        raise ValueError('LDPC and Turbo must transmit the same number of bits')
    config = dict(A=A, target_rate=rate, ebn0_values=ebn0_values, max_blocks=max_blocks,
                  sampling_rule='fixed_frames_per_snr',
                  min_block_errors_recommended=min_errors, seed=seed,
                  LDPC=ldpc.metadata, Turbo=turbo.metadata,
                  Uncoded=dict(effective_rate=1.,crc_bits=0),
                  pilot=True,
                  fairness=f'Same {A} payload bits, QPSK Es=1, common standard Gaussian samples, '
                           f'LDPC/Turbo E={ldpc.G}; R=A/E accounts for CRC/termination overhead. '
                           f'LDPC has TB CRC{ldpc.metadata["CRC"]}, Turbo no CRC; '
                           'BLER uses actual payload mismatches for all. '
                           'Iterations have different computational meanings across decoders.')
    config_path = output/'demo1_config.json'
    environment_path = output/'environment.json'
    raw_path = output/'demo1_frames.csv'
    environment = manifest()
    if resume:
        missing = [path.name for path in (config_path, environment_path, raw_path)
                   if not path.is_file()]
        if missing:
            raise ValueError('Resume checkpoint is missing ' + ', '.join(missing))
        prior_environment = json.loads(environment_path.read_text(encoding='utf-8'))
        fingerprint_keys = ('source_sha256', 'packages', 'python', 'platform')
        if (not isinstance(prior_environment, dict)
                or any(prior_environment.get(key) != environment[key] for key in fingerprint_keys)):
            raise ValueError('Resume environment fingerprint differs, use a new output directory')
        if json.loads(config_path.read_text(encoding='utf-8')) != config:
            raise ValueError('Resume configuration differs, use a new output directory')
        raw = _read_demo1_frames(raw_path, ebn0_values, max_blocks)
    else:
        output.mkdir(parents=True, exist_ok=True)
        (output/'demo1_summary.csv').unlink(missing_ok=True)
        (output/'demo1_pilot.png').unlink(missing_ok=True)
        raw = []
        # Replace the old raw data before publishing the new run's provenance.
        write_csv(raw_path, raw, _FRAME_FIELDS)
        write_json(config_path, config)
        write_json(environment_path, environment)

    # Warm JIT and assert lossless recovery before timing any experiment.
    warm = np.random.default_rng(seed).integers(0,2,A)
    wf = ldpc.encode(warm)
    assert np.array_equal(ldpc.decode((1.-2*wf.tx)*30).payload, warm)
    wt = turbo.encode(warm)
    assert np.array_equal(turbo.decode((1.-2*wt)*30)[0], warm)
    summaries = []
    for point, ebn0 in enumerate(ebn0_values):
        rows = [r for r in raw if r['ebn0_db'] == ebn0]
        completed = len(rows) // len(_DEMO1_SCHEMES)
        for frame_index in range(completed, max_blocks):
            # Independent per-frame seed permits exact resume without serializing RNG state.
            rng = np.random.default_rng(np.random.SeedSequence([seed, point, frame_index]))
            payload = rng.integers(0,2,A)
            noise = rng.normal(size=(max(ldpc.G,turbo.E,A)//2,2))
            for name in _DEMO1_SCHEMES:
                start = perf_counter()
                if name == 'LDPC':
                    transmitted = ldpc.encode(payload).tx
                elif name == 'LTE Turbo':
                    transmitted = turbo.encode(payload)
                else:
                    transmitted = payload
                encode_seconds = perf_counter()-start
                effective_rate = A/len(transmitted)
                received, sigma2 = channel(transmitted, ebn0, effective_rate, noise)
                start = perf_counter()
                if name == 'LDPC':
                    decoded = ldpc.decode(received)
                    bits, iterations = decoded.payload, float(np.mean(decoded.iterations))
                elif name == 'LTE Turbo':
                    bits, iterations = turbo.decode(received)
                else:
                    bits, iterations = received < 0, 0
                decode_seconds = perf_counter()-start
                record = dict(ebn0_db=float(ebn0), frame=frame_index, scheme=name,
                              bit_errors=int(np.count_nonzero(bits!=payload)),
                              decode_seconds=decode_seconds, encode_seconds=encode_seconds,
                              iterations=int(iterations), sigma2=sigma2, effective_rate=effective_rate)
                raw.append(record)
                rows.append(record)
            if (frame_index+1)%10 == 0:
                write_csv(raw_path, raw, _FRAME_FIELDS)
        for name in _DEMO1_SCHEMES:
            stats = block_statistics([r for r in rows if r['scheme']==name], A)
            summaries.append(dict(ebn0_db=ebn0, scheme=name, **stats,
                                  recommended_error_count_met=stats['block_errors'] >= min_errors))
        write_csv(raw_path, raw, _FRAME_FIELDS)
        write_csv(output/'demo1_summary.csv', summaries)
        print(f'Eb/N0={ebn0:g} dB: '+', '.join(f'{r["scheme"]} {r["block_errors"]}/{r["blocks"]}'
                    for r in summaries[-3:]), flush=True)
    plot_comparison(output, summaries, A=A, rate=rate)
    return summaries


def plot_comparison(output, summaries, *, A=1024, rate=.5):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1,2,figsize=(12,4.8))
    colors = {'LDPC':'#175777','LTE Turbo':'#bb5c22','Uncoded':'#74787d'}
    for name, color in colors.items():
        rows = [r for r in summaries if r['scheme']==name]
        measured = [r for r in rows if r['block_errors']]
        if measured:
            x = np.array([r['ebn0_db'] for r in measured])
            y = np.array([r['bler'] for r in measured])
            axes[0].errorbar(x,y,yerr=[y-[r['bler_ci95_low'] for r in measured],
                np.array([r['bler_ci95_high'] for r in measured])-y],fmt='o-',capsize=3,color=color,label=name)
        zeros = [r for r in rows if not r['block_errors']]
        if zeros:
            axes[0].scatter([r['ebn0_db'] for r in zeros],[r['zero_error_upper95'] for r in zeros],
                             marker='v',facecolors='none',edgecolors=color,label=name+' zero errors: upper95')
        axes[1].plot([r['ebn0_db'] for r in rows],[1000*r['mean_decode_seconds'] for r in rows],
                     'o-',color=color,label=name)
    axes[0].set(yscale='log',xlabel='Eb/N0 (dB), per payload bit',ylabel='Payload BLER',ylim=(.001,1.2))
    axes[1].set(yscale='log',xlabel='Eb/N0 (dB)',ylabel='Mean warm decoding time (ms / block)')
    for ax in axes:
        ax.grid(alpha=.25,which='both')
        ax.legend(fontsize=8)
    fig.suptitle(f'PILOT ONLY | A={A} | QPSK + AWGN | coded target R={rate:.6g} | 95% binomial intervals')
    fig.tight_layout()
    fig.savefig(Path(output)/'demo1_pilot.png',dpi=170)
    plt.close(fig)


def demo1_sweep(output, payloads=(1024,2048,4096), rates=(1/3,.5,2/3),
                ebn0_values=DEFAULT_EBN0, max_blocks=200, min_errors=30,
                seed=20261126, resume=False):
    """Run the Cartesian product, retaining independent checkpoints per case."""
    from fractions import Fraction
    from lte_turbo import LTETurbo
    payloads, rates, ebn0_values = list(payloads), list(rates), list(ebn0_values)
    if (not payloads or not rates or len(set(payloads)) != len(payloads)
            or len(set(rates)) != len(rates)):
        raise ValueError('Payloads and rates must be nonempty and distinct')
    case_rates=[Fraction(rate).limit_denominator(1000000) for rate in rates]
    if len(set(case_rates)) != len(case_rates):
        raise ValueError('Rates map to the same case directory; choose more separated rates')
    if (not ebn0_values or not np.all(np.isfinite(ebn0_values))
            or len(set(ebn0_values)) != len(ebn0_values)):
        raise ValueError('SNR points must be a non-empty sequence of distinct finite values')
    try:
        max_blocks,min_errors,seed=index(max_blocks),index(min_errors),index(seed)
    except TypeError as exc:
        raise ValueError('Sampling arguments must be integers') from exc
    if max_blocks<1 or min_errors<1 or seed<0:
        raise ValueError('Sampling counts must be positive and seed nonnegative')
    # Preflight every configuration before starting the first expensive run.
    for A in payloads:
        for rate in rates:
            LTETurbo(A=A, rate=rate)
            NRLink(A, rate)
    plan = dict(payloads=payloads,rates=rates,ebn0_values=ebn0_values,
                max_blocks=max_blocks,min_errors=min_errors,seed=seed,
                sampling='fixed frames per configuration and SNR',
                note='Uncoded R=1. Common payload/noise within paired comparisons. '
                     'Same seed across rates; uncoded rows are repeated baselines, not extra independent samples.')
    output = Path(output)
    plan_path = output/'demo1_sweep_config.json'
    if resume and (not plan_path.is_file() or
                   json.loads(plan_path.read_text(encoding='utf-8')) != plan):
        raise ValueError('Resume sweep configuration differs or is missing')
    if not resume:
        output.mkdir(parents=True,exist_ok=True)
        write_json(plan_path,plan)
    combined = []
    for A in payloads:
        for rate in rates:
            fraction = Fraction(rate).limit_denominator(1000000)
            case = output/f'A{A}_R{fraction.numerator}_{fraction.denominator}'
            print(f'\n=== Payload A={A}, target rate={fraction} ===', flush=True)
            rows = demo1(case,ebn0_values,max_blocks,min_errors,seed,
                         resume=resume and case.exists(),payload_bits=A,rate=rate)
            combined.extend(dict(payload_bits=A,target_rate=rate,**row) for row in rows)
            write_csv(output/'demo1_sweep_summary.csv',combined)
    from sweep_figures import plot_sweep
    plot_sweep(output,combined,payloads,rates,max_blocks)
    return combined
