# 5G NR LDPC simulation

Python link-level simulation of NR LDPC, LTE Turbo, and uncoded QPSK over AWGN. No MATLAB, GNU Radio, or USRP is required.

## Code structure

| Module | Responsibility |
|---|---|
| `run_demo.py` | Parse CLI arguments and select the experiment |
| `experiments.py` | Run simulations, save measurements, and calculate statistics |
| `nr_link.py` | NR CRC, segmentation, LDPC, rate matching/recovery, QPSK, and NMS |
| `lte_turbo.py` | LTE Turbo encoder and iterative max-log-MAP decoder |
| `demo2_walkthrough.py` | Present captured Demo 2 state in English |
| `plotting.py` | Draw BER/BLER for one configuration or a payload/rate sweep |
| `text_payload.py` | Convert exact UTF-8 messages to payload bits and decode received bytes |
| `demo2_gui.py` | Interactive text input, actual decoded output, and CRC/error results |

The modules include English comments explaining the key calculations. Payload, code rate, SNR points, and block count remain configurable; plots use the actual run configuration.

## Setup

Install **Python 3.12**, then double-click `SETUP.cmd` to create a virtual environment and install the pinned dependencies. Internet access is needed for installation.

## Demo 1: coding performance

Double-click `RUN_DEMO1.cmd`.

- Payload: 2,048 bits; coded effective payload rate: 1/2.
- Eb/N0: 0 to 2 dB in 0.25 dB steps; 200 blocks per point.
- Demo 1 automatically generates **BER on the left and BLER on the right** in `results/demo1/demo1_BER_BLER.png`.
- Raw frame measurements, configuration, and summaries are saved alongside the plots.

The first run includes Numba compilation. Run the experiment before a presentation.

## Demo 2: detailed NR processing

Double-click `RUN_DEMO2.cmd` to open the English text input/output window.

1. Edit the input or use **Load sample (10,000 bits)**. The bundled sample is a meaningful paragraph of exactly 1,250 UTF-8 bytes, with no padding.
2. Choose Eb/N0, then click **Run transmission**.
3. Compare the actual received text with the original. The output includes the selected BG, Zc, code-block count, iterations, CRC, UTF-8 validity, and payload error count.
4. Inspect the separate noiseless-verification tab. Click **Expand step details** above the log to open a resizable viewer, select **All steps** or an individual step, navigate with **Previous / Next**, and adjust text size with **A- / A+**. Text runs include **Step 0: Text to UTF-8 payload bits**, followed by the existing NR **Steps 1-11**. Step 0 reports the actual byte/bit counts, any application padding, an example byte-to-bit conversion, and an input round-trip check. The viewer refreshes after each run.

Messages do **not** need to contain exactly 10,000 bits. The code follows the actual UTF-8 byte length, up to 16,384 bytes. For messages below the current encoder's 640-bit minimum, the interface discloses zero padding separately from text bits and LDPC filler. The receiver uses the known message byte count as framing metadata; it does not use the original text to repair errors.

A failed CRC marks the output as unverified. Corrupted UTF-8 is shown with replacement characters, and the raw received bytes are saved. Every GUI run uses a separate folder under `results/text_demo`.

The same pipeline can run from the CLI:

```powershell
.\.venv\Scripts\python.exe run_demo.py demo2 --text "HELLO LDPC" --ebn0 2 --output results/message
.\.venv\Scripts\python.exe run_demo.py demo2 --text-file message.txt --output results/from_file
.\.venv\Scripts\python.exe run_demo.py demo2 --sample-text --step --trace-check 0 --output results/text_steps
```

To reproduce the original random 10,000-bit experiment, omit all text/GUI options:

```powershell
.\.venv\Scripts\python.exe run_demo.py demo2 --ebn0 2 --output results/original_bits
```

Changing the message changes the payload, noise realization, and potentially the NR configuration. Previously reported iteration/error counts describe the original saved experiment and must not be assumed for new text.

## Full payload and rate sweep

```powershell
.\.venv\Scripts\python.exe run_demo.py demo1 --payloads 1024 2048 4096 --rates 1/3 1/2 2/3 --blocks 200 --output results/sweep
```

See **USAGE.txt** for detailed instructions and the meaning of zero-error markers. BER/BLER plotting is called automatically by `experiments.py` through `plotting.py` and follows the actual payload, rate, SNR points, and number of blocks. Decoding times remain available in the CSV summary.

## Scope

The transmitter uses `py3gpp` for NR building blocks. This project implements and evaluates a layered NMS decoder and integrates the link simulation. Results describe these code configurations and decoder settings over AWGN; they do not measure hardware modem throughput. Zero observed errors do not establish a zero underlying error probability.

Only source code, launchers, dependency pins, and instructions are tracked. Environments, generated results, caches, and ZIP archives are excluded.
