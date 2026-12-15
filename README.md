# 5G NR LDPC teaching demos

Python simulations for learning how channel coding works. Demo 1 compares
NR LDPC, LTE Turbo, and uncoded QPSK. Demo 2 follows one NR transport block
and can transmit readable UTF-8 text through an AWGN channel.

## Start here

1. Install **Python 3.12**.
2. Double-click **SETUP.cmd** once to create the environment and install dependencies.
3. Double-click **RUN_DEMO2.cmd** for the text input/output interface.
4. Click **Run transmission**, then **Expand step details** to inspect Steps 0-11.

The first numerical run includes Numba compilation. Later runs use its cache.
MATLAB, GNU Radio, and USRP are not required.

## Project layout

```text
thht/
├── run_demo.py                  # Command-line entry point
├── ldpc_demo/
│   ├── __init__.py              # Package description
│   ├── experiments.py           # Demo orchestration and measurements
│   ├── text_payload.py          # UTF-8 text and application padding
│   ├── nr_link.py               # NR transmitter and layered NMS receiver
│   ├── lte_turbo.py             # LTE Turbo comparison baseline
│   ├── plotting.py              # BER/BLER figures
│   ├── walkthrough.py           # Numbered explanations of actual state
│   └── gui.py                   # Text interface and expanded step viewer
├── examples/
│   └── message_10000_bits.txt   # Meaningful 1,250-byte sample paragraph
├── requirements-lock.txt        # Pinned runtime dependencies
├── SETUP.cmd                    # Windows setup
├── RUN_DEMO1.cmd                # Comparison experiment
├── RUN_DEMO2.cmd                # Interactive text experiment
└── README.md                    # Setup, usage, and reading guide
```

`results/`, `.venv/`, and `__pycache__/` contain local runtime artifacts.
They are excluded from Git. They are not additional source modules.

## Read the code in this order

| Order | File and function | What to understand |
|---|---|---|
| 1 | [run_demo.py](run_demo.py): `main()` | How CLI options select an experiment |
| 2 | [experiments.py](ldpc_demo/experiments.py): `demo2()` | The complete transmitter-to-receiver sequence |
| 3 | [text_payload.py](ldpc_demo/text_payload.py): `text_to_payload()` | UTF-8 bytes, payload bits, and short-message padding |
| 4 | [nr_link.py](ldpc_demo/nr_link.py): `NRLink.encode()` | CRC, segmentation, LDPC encoding, and rate matching |
| 5 | [experiments.py](ldpc_demo/experiments.py): `channel()` and Demo 2's channel block | QPSK, AWGN, noise variance, and LLRs |
| 6 | [nr_link.py](ldpc_demo/nr_link.py): `recover()`, `decode()`, `_decode_nms()` | LLR recovery and iterative error correction |
| 7 | [experiments.py](ldpc_demo/experiments.py): `demo1()` and `block_statistics()` | Fair comparisons, BER, BLER, and confidence intervals |
| 8 | [lte_turbo.py](ldpc_demo/lte_turbo.py): `LTETurbo` | The convolutional-code comparison baseline |
| 9 | [walkthrough.py](ldpc_demo/walkthrough.py), [plotting.py](ldpc_demo/plotting.py), [gui.py](ldpc_demo/gui.py) | How measured state becomes logs, charts, and interface output |

Start with the high-level functions before studying individual decoder edges.
Keep the expanded step viewer open while reading `NRLink.encode()` and `decode()`.

### Symbols used throughout the code

| Symbol | Meaning |
|---|---|
| `A` | Useful payload bits, before the transport-block CRC |
| `B` | Transport bits after adding the TB CRC |
| `C` | Number of code blocks |
| `Zc` | LDPC lifting size |
| `K` | Information positions per code block, including CRC/filler |
| `F` | NULL filler positions per code block |
| `N_full` | Full codeword length before puncturing |
| `N` | Codeword positions after removing the leading `2*Zc` bits |
| `E` | Transmitted bits for one code block |
| `G` | Total transmitted bits for the transport block |
| `A/G` | Actual effective payload rate |
| `sigma2` | AWGN variance per real component, not total complex variance |
| LLR | Log-likelihood ratio; positive favors bit 0 |
| Syndrome weight | Unsatisfied parity checks, not a payload bit-error count |

The original payload is used only to measure errors and compare results.
It does not influence decoder message updates or stopping.

## Demo 2: text input/output

Open **RUN_DEMO2.cmd**. The sample is exactly **1,250 UTF-8 bytes = 10,000 bits**
and needs no application padding. You can replace it with English, Vietnamese,
or other UTF-8 text, or open a text file.

The interface reports the actual UTF-8 byte count, text bits, application padding,
and NR payload length. Messages do not need to contain exactly 10,000 bits.
The maximum text size is 16,384 UTF-8 bytes.

The current encoder supports `A >= 640`. Shorter messages receive disclosed zero
padding up to 640 bits. This application padding differs from the LDPC filler
added later. The receiver knows the message byte count as framing metadata.

After running, compare the actual decoded text with the original. Read the CRC,
payload error count, text match, BG, Zc, block count, and iteration count.
The noiseless-verification tab checks that the processing chain itself works.
A failed CRC marks the noisy result as unverified; invalid UTF-8 uses visible
replacement characters. The actual received bytes are also saved as `.bin` files.

### Expanded processing steps

**Expand step details** opens one resizable, read-only window. Select **All steps**
or an individual step, use **Previous / Next**, and adjust text size with **A- / A+**.
The viewer refreshes after a new transmission.

- **Step 0:** text to UTF-8 bytes and payload bits, with actual padding counts.
- **Steps 1-7:** TB CRC, base graph, segmentation/CB CRC, lifting/filler,
  encoding, puncturing, rate matching/interleaving.
- **Steps 8-11:** QPSK/AWGN, LLR/rate recovery, NMS decoding, CRC/reassembly.

The viewer inspects captured results; it does not pause numerical decoding.
For Enter-to-continue execution, use the CLI `--step` option.

### CLI examples

Run these commands from the project folder in PowerShell:

```powershell
# Transmit a custom message.
.\.venv\Scripts\python.exe run_demo.py demo2 --text "HELLO LDPC" --ebn0 2 --output results/message

# Read a UTF-8 file.
.\.venv\Scripts\python.exe run_demo.py demo2 --text-file message.txt --output results/from_file

# Inspect the 10,000-bit text sample with Enter prompts.
.\.venv\Scripts\python.exe run_demo.py demo2 --sample-text --step --trace-check 0 --output results/text_steps

# Reproduce the original random 10,000-bit experiment.
.\.venv\Scripts\python.exe run_demo.py demo2 --ebn0 2 --output results/original_bits
```

The original random payload, at the default seed, takes 6 iterations per code
block at 2 dB and has zero payload errors. Its -3 dB case reaches 30 iterations
per block, fails CRC, and has 2,940 payload errors. New text must be measured
again; those outcomes are not promised for other messages.

## Demo 1: coding comparison

Open **RUN_DEMO1.cmd** to compare three branches using payload `A = 2048`, coded
rate `1/2`, `Eb/N0 = 0:0.25:2 dB`, and 200 blocks per point. The uncoded branch
uses rate 1. The output figure has **BER on the left and BLER on the right**:

```text
results/demo1/demo1_BER_BLER.png
```

The CLI can use different payloads, rates, SNR points, and sample counts:

```powershell
# Quick execution check, not a statistical performance claim.
.\.venv\Scripts\python.exe run_demo.py demo1 --payloads 1024 --rates 2/3 --snrs 0 1 2 --blocks 10 --output results/quick_check

# Full nine-configuration payload/rate sweep.
.\.venv\Scripts\python.exe run_demo.py demo1 --payloads 1024 2048 4096 --rates 1/3 1/2 2/3 --blocks 200 --output results/sweep
```

`block_statistics()` computes BER from wrong payload bits and BLER from blocks
with at least one payload error. Sampling uses a fixed block count per point.
`min_errors` is a reporting threshold, not an early-stopping rule.

### Plot markers

- **x on BER:** zero observed bit errors, displayed at a plotting floor because
  a logarithmic axis cannot include zero. This position is not a confidence bound.
- **Open downward triangle on BLER:** zero observed block errors, displayed at the
  one-sided 95% upper bound. For 0/200 errors, the bound is about 1.49%.

Zero observed errors do not establish a zero underlying error probability.
Decoding times describe this CPU implementation, not 5G modem throughput.

## Results and reproducibility

Demo 1 saves the configuration, environment/source hashes, raw-frame CSV, summary
CSV, and figures. Each GUI run uses a timestamped folder under `results/text_demo`.
Demo 2 also saves the complete walkthrough, JSON trace, NPZ vectors, iteration
statistics, original text, recovered text, and actual received message bytes.

Resume accepts only an identical configuration, code fingerprint, and runtime.
Use a new output folder after changing the source layout or dependencies.
Previously saved results remain available; the cleanup does not rewrite them.

## Comment and docstring conventions

- PEP 8 formatting with an 88-character formatter target.
- PEP 257 docstrings with Google-style `Args`, `Returns`, `Raises`, and `Attributes`.
- English comments explain assumptions, units, and non-obvious algorithm choices.
- Keep established mathematical names (`A`, `Zc`, `K`, `LLR`) consistent with the report.
- Avoid comments that only repeat an assignment or loop.

To format and check source with Ruff as a development tool:

```powershell
ruff format --target-version py312 run_demo.py ldpc_demo
ruff check --select E4,E7,E9,F,I --target-version py312 run_demo.py ldpc_demo
```

## Scope

py3gpp provides NR tables and transmitter building blocks. The project implements
and evaluates rate recovery and a layered NMS decoder, and integrates the link
simulation. Results describe the tested coding configurations over AWGN, with one
QPSK layer, full circular buffers, and no USRP, core network, or HARQ combining.
