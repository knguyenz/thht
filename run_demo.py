"""Command-line entry point: parse parameters and select Demo 1 or Demo 2.

CLI: python run_demo.py all --output results/pilot"""
import argparse
import sys
from pathlib import Path
from fractions import Fraction
from experiments import demo1, demo2, demo1_sweep, DEFAULT_EBN0


def parse_rate(value):
    """Accept a code rate as a fraction (1/2) or a decimal (0.5)."""
    try:
        rate = float(Fraction(value))
    except (ValueError, ZeroDivisionError, OverflowError) as exc:
        raise argparse.ArgumentTypeError('Use a decimal or fraction such as 1/3') from exc
    if not 0 < rate < 1:
        raise argparse.ArgumentTypeError('Rate must be in (0, 1)')
    return rate


def main():
    """Validate parameters and dispatch to the experiments module."""
    parser = argparse.ArgumentParser(description='LDPC 5G NR link demo; no MATLAB, USRP or GNU Radio')
    parser.add_argument('demo', choices=['demo1','demo2','all'], nargs='?',default='all')
    parser.add_argument('--output',type=Path,default=Path('results/pilot'))
    parser.add_argument('--blocks',type=int,default=100,help='Fixed frames per SNR point (pilot)')
    parser.add_argument('--min-errors',type=int,default=30,help='Recommended error-count threshold; does not stop sampling')
    parser.add_argument('--seed',type=int,default=20261126)
    parser.add_argument('--ebn0',type=float,default=2.,help='Demo2 noisy case Eb/N0')
    parser.add_argument('--snrs',type=float,nargs='+',default=list(DEFAULT_EBN0),
                        help='Demo1 Eb/N0 points; default 0:0.25:2 dB')
    parser.add_argument('--payloads',type=int,nargs='+',default=[1024],choices=[1024,2048,4096],
                        help='Demo1 payload lengths; multiple values run a sweep')
    parser.add_argument('--rates',type=parse_rate,nargs='+',default=[.5],
                        help='Demo1 target payload rates, e.g. 1/3 1/2 2/3')
    parser.add_argument('--resume',action='store_true')
    parser.add_argument('--step', action='store_true', help='Demo2: press Enter after each processing block')
    parser.add_argument('--trace-check', type=int, default=None,
                        help='Demo2: trace a zero-based row of the actual full lifted H')
    parser.add_argument('--gui', action='store_true', help='Demo2: open interactive text input/output')
    message = parser.add_mutually_exclusive_group()
    message.add_argument('--text', help='Demo2: transmit this exact UTF-8 message')
    message.add_argument('--text-file', type=Path, help='Demo2: read a UTF-8 message from a file')
    message.add_argument('--sample-text', action='store_true', help='Demo2: use the 10,000-bit text sample')
    args = parser.parse_args()
    if args.blocks < 1 or args.min_errors < 1 or args.seed < 0:
        parser.error('blocks/min-errors must be positive; seed nonnegative')
    if len(set(args.payloads)) != len(args.payloads) or len(set(args.rates)) != len(args.rates):
        parser.error('Payloads and rates must be distinct')
    has_text = args.text is not None or args.text_file is not None or args.sample_text
    if args.demo == 'demo1' and (args.step or args.trace_check is not None or has_text or args.gui):
        parser.error('Text, GUI, step and trace options require demo2 or all')
    if args.trace_check is not None and args.trace_check < 0:
        parser.error('--trace-check must be nonnegative and within the actual H')
    if args.gui and (args.demo != 'demo2' or args.step or has_text or args.trace_check is not None):
        parser.error('--gui requires demo2 and cannot be combined with text, step or trace options')
    if args.step and not sys.stdin.isatty():
        parser.error('--step requires an interactive terminal; omit --step for redirected stdin')
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8')
    if args.gui:
        from demo2_gui import launch
        launch(output_root=args.output, ebn0=args.ebn0, seed=args.seed)
        return
    text = args.text
    try:
        if args.text_file is not None:
            text = args.text_file.read_text(encoding='utf-8-sig')
        elif args.sample_text:
            from text_payload import load_sample_text
            text = load_sample_text()
        if text is not None:
            from text_payload import text_to_payload
            text_to_payload(text)
    except (OSError, UnicodeError, ValueError) as exc:
        parser.error(str(exc))
    if args.demo in ('demo2','all'):
        from demo2_walkthrough import Presenter
        presenter = Presenter(step=args.step, stream=sys.stdout)
        trace_row = 0 if args.step and args.trace_check is None else args.trace_check
        try:
            trace = demo2(args.output, args.ebn0, args.seed, trace_check=trace_row, presenter=presenter, text=text)
        except ValueError as exc:
            parser.error(str(exc))
        for case in ('noiseless','noisy'):
            r = trace[case]
            print(case, 'payload errors=',r['payload_bit_errors'], 'CRC=',r['tb_crc_ok'],
                  'iterations=',r['iterations'])
        if not trace['noiseless']['payload_match'] or not trace['noiseless']['tb_crc_ok']:
            raise RuntimeError('Noiseless check failed')
    if args.demo in ('demo1','all'):
        if len(args.payloads) == len(args.rates) == 1:
            demo1(args.output,args.snrs,args.blocks,args.min_errors,args.seed,args.resume,
                  payload_bits=args.payloads[0],rate=args.rates[0])
        else:
            demo1_sweep(args.output,args.payloads,args.rates,args.snrs,args.blocks,
                        args.min_errors,args.seed,args.resume)
    print('Results:',args.output.resolve())


if __name__ == '__main__':
    main()
