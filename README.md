# 5G NR LDPC simulation

Python link-level simulation of NR LDPC, LTE Turbo, and uncoded QPSK over AWGN. No MATLAB, GNU Radio, or USRP is required.

## Setup

Install **Python 3.12**, then double-click `CAI_DAT.cmd` to create a virtual environment and install the pinned dependencies. Internet access is needed for installation.

## Demo 1: coding performance

Double-click `CHAY_DEMO1.cmd`.

- Payload: 2,048 bits; coded effective payload rate: 1/2.
- Eb/N0: 0 to 2 dB in 0.25 dB steps; 200 blocks per point.
- After simulation, the launcher generates **BER on the left and BLER on the right** in `results/demo1/slide11_BER_BLER.png`.
- Raw frame measurements, configuration, and summaries are saved alongside the plots.

The first run includes Numba compilation. Run the experiment before a presentation.

## Demo 2: detailed NR processing

Double-click `CHAY_DEMO2.cmd`, then press Enter to advance through the English walkthrough. The demo follows a 10,000-bit payload through CRC, segmentation, LDPC encoding, rate matching, QPSK, AWGN, rate recovery, and layered normalized min-sum decoding.

For a fast run without Enter prompts:

```powershell
.\.venv\Scripts\python.exe run_demo.py demo2 --ebn0 2 --output results/demo2_fast
```

For the low-SNR example:

```powershell
.\.venv\Scripts\python.exe run_demo.py demo2 --ebn0 -3 --output results/demo2_low
```

## Full payload and rate sweep

```powershell
.\.venv\Scripts\python.exe run_demo.py demo1 --payloads 1024 2048 4096 --rates 1/3 1/2 2/3 --blocks 200 --output results/sweep
```

See **HUONG_DAN.txt** for Vietnamese instructions and the meaning of zero-error markers. The `plot_slide11.py` helper is specifically for the 2,048-bit, rate-1/2, 200-block, nine-point comparison.

## Scope

The transmitter uses `py3gpp` for NR building blocks. This project implements and evaluates a layered NMS decoder and integrates the link simulation. Results describe these code configurations and decoder settings over AWGN; they do not measure hardware modem throughput. Zero observed errors do not establish a zero underlying error probability.

Only source code, launchers, dependency pins, and instructions are tracked. Environments, generated results, caches, and ZIP archives are excluded.
