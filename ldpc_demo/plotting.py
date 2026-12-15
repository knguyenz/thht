"""Draw single-configuration and payload/rate-sweep performance figures.

Use measured BER/BLER without smoothing or modifying error counts.
An x marks zero observed BER at a plotting floor. An open downward triangle
marks the one-sided 95% BLER upper bound when no block errors are observed.
"""

from fractions import Fraction
from pathlib import Path

import numpy as np
from scipy.special import erfc

SCHEMES = ("LDPC", "LTE Turbo", "Uncoded")

COLORS = {"LDPC": "#17658a", "LTE Turbo": "#c36a25", "Uncoded": "#6d747b"}


def plot_sweep(output, records, payloads, rates, blocks):
    """Plot measured BER/BLER for every payload/rate configuration.

    Args:
        output (Path): Figure output folder.
        records (list): Rows with payload_bits, target_rate, scheme, and metrics.
        payloads (sequence): Payload values defining the grid rows.
        rates (sequence): Rates defining the grid columns.
        blocks (int): Fixed sample count printed in the figure description.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    output = Path(output)
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "svg.fonttype": "none",
        }
    )
    for metric in ("bler", "ber"):
        bler_points = [
            float(r["bler"]) if r["bler"] else float(r["zero_error_upper95"])
            for r in records
        ]
        bler_floor = min(0.002, min(bler_points) * 0.4)
        positive_ber = [float(r["ber"]) for r in records if r["ber"] > 0]
        ber_floor = min(7e-7, min(positive_ber) * 0.4) if positive_ber else 7e-7
        ber_ceiling = min(1.05, max(0.2, max(positive_ber, default=0.0) * 1.15))
        fig, axes = plt.subplots(
            len(payloads),
            len(rates),
            squeeze=False,
            figsize=(5 * len(rates), 3.45 * len(payloads)),
            sharex=True,
            sharey=True,
        )
        for i, A in enumerate(payloads):
            for j, rate in enumerate(rates):
                ax = axes[i, j]
                selected = [
                    r
                    for r in records
                    if r["payload_bits"] == A and r["target_rate"] == rate
                ]
                for name, color in COLORS.items():
                    rows = sorted(
                        (r for r in selected if r["scheme"] == name),
                        key=lambda r: r["ebn0_db"],
                    )
                    x = np.array([r["ebn0_db"] for r in rows])
                    y = np.array([r[metric] for r in rows])
                    measured = y > 0
                    ax.plot(
                        x,
                        np.where(measured, y, np.nan),
                        "o-",
                        color=color,
                        ms=4,
                        lw=1.5,
                        label=name,
                    )
                    if metric == "bler":
                        low = np.array([r["bler_ci95_low"] for r in rows])
                        high = np.array([r["bler_ci95_high"] for r in rows])
                        ax.fill_between(
                            x, low, high, where=measured, color=color, alpha=0.12
                        )
                        if np.any(~measured):
                            ax.scatter(
                                x[~measured],
                                [
                                    r["zero_error_upper95"]
                                    for r in rows
                                    if r["bler"] == 0
                                ],
                                marker="v",
                                facecolors="none",
                                edgecolors=color,
                                s=45,
                                zorder=4,
                            )
                    elif np.any(~measured):
                        # Zero observed BER is a count, not a bit-independent confidence bound.
                        ax.scatter(
                            x[~measured],
                            np.full(np.count_nonzero(~measured), ber_floor * 1.5),
                            marker="x",
                            color=color,
                            s=22,
                            zorder=4,
                        )
                if len(x):
                    grid = (
                        np.linspace(float(min(x)), float(max(x)), 100)
                        if len(x) > 1
                        else x
                    )
                    pb = 0.5 * erfc(np.sqrt(10 ** (grid / 10)))
                    theoretical = (
                        pb if metric == "ber" else -np.expm1(A * np.log1p(-pb))
                    )
                    ax.plot(
                        grid,
                        theoretical,
                        ":",
                        color="#222222",
                        lw=1.5,
                        label="Uncoded theory",
                    )
                ax.set_title(
                    f"A = {A:,} bits  |  coded target R = {Fraction(rate).limit_denominator(1000)}",
                    loc="left",
                    fontsize=10,
                    fontweight="bold",
                )
                ax.set_yscale("log")
                ax.set_ylim(
                    (bler_floor, 1.2) if metric == "bler" else (ber_floor, ber_ceiling)
                )
                ax.set_xticks([0, 0.5, 1, 1.5, 2])
                ax.grid(which="major", alpha=0.22)
                if i == len(payloads) - 1:
                    ax.set_xlabel(r"$E_b/N_0$ (dB, per payload bit)")
                if j == 0:
                    ax.set_ylabel("Payload " + metric.upper())
        handles = [
            Line2D([0], [0], marker="o", color=c, label=n) for n, c in COLORS.items()
        ]
        handles.append(
            Line2D([0], [0], ls=":", color="#222222", label="Uncoded AWGN theory")
        )
        if metric == "bler":
            handles.append(
                Line2D(
                    [0],
                    [0],
                    marker="v",
                    ls="",
                    mfc="none",
                    color="#555555",
                    label="0 block errors: one-sided 95% upper bound",
                )
            )
        else:
            handles.append(
                Line2D(
                    [0],
                    [0],
                    marker="x",
                    ls="",
                    color="#555555",
                    label="0 bit errors observed (shown at plot floor)",
                )
            )
        fig.legend(
            handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=9
        )
        fig.suptitle(
            f"NR LDPC vs LTE Turbo vs uncoded QPSK | {metric.upper()}\n"
            f"Fixed-sample pilot: AWGN, RV0, {blocks} blocks/point; LDPC: NMS (20 max), Turbo: max-log-MAP (6)",
            fontsize=14,
            y=0.99,
        )
        fig.tight_layout(rect=(0, 0.075, 1, 0.94))
        for extension in ("png", "svg"):
            fig.savefig(output / f"demo1_sweep_{metric}.{extension}", dpi=190)
        plt.close(fig)


def plot_comparison(output, summaries, *, A=1024, rate=0.5):
    """Plot payload BER and BLER for one actual simulation configuration.

    Args:
        output (Path): Folder for demo1_BER_BLER.png and its editable SVG.
        summaries (list): Per-SNR measurements for all three schemes.
        A (int): Actual payload length printed in the title.
        rate (float): Coded target rate printed in the title.

    Notes:
        Axis limits include all measured values. Zero-error markers represent
        plotting conventions or confidence limits, never fabricated errors.
    """
    from fractions import Fraction

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FuncFormatter
    from scipy.special import erfc

    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    snrs = sorted({r["ebn0_db"] for r in summaries})
    positive_ber = [r["ber"] for r in summaries if r["ber"] > 0]
    zero_ber_floor = min(1.5e-6, min(positive_ber, default=1.0) * 0.2)
    ber_ceiling = min(1.05, max(0.24, max(positive_ber, default=0.0) * 1.2))
    bler_points = [
        r["bler"] if r["bler"] else r["zero_error_upper95"] for r in summaries
    ]
    bler_floor = min(0.002, min(bler_points) * 0.35)
    counts = sorted({r["blocks"] for r in summaries})
    sampling = (
        f"{counts[0]} blocks/point"
        if len(counts) == 1
        else f"{counts[0]}-{counts[-1]} blocks/point"
    )
    colors = ("#17658a", "#c26925", "#737a80")
    markers = ("o", "s", "^")
    style = {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 12.5,
        "axes.titlesize": 13,
        "axes.labelsize": 13,
        "xtick.labelsize": 11,
        "ytick.labelsize": 11,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "svg.fonttype": "none",
        "savefig.facecolor": "white",
    }
    with plt.rc_context(style):
        fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.6))
        for ax, metric, title in zip(
            axes, ("ber", "bler"), ("(a) Bit error rate", "(b) Block error rate")
        ):
            for name, color, marker, size in zip(
                SCHEMES, colors, markers, (95, 53, 22)
            ):
                rows = sorted(
                    (r for r in summaries if r["scheme"] == name),
                    key=lambda r: r["ebn0_db"],
                )
                x = np.array([r["ebn0_db"] for r in rows])
                y = np.array([r[metric] for r in rows])
                measured = y > 0
                ax.plot(
                    x,
                    np.where(measured, y, np.nan),
                    color=color,
                    marker=marker,
                    ms=4.5,
                    lw=1.6,
                    mew=0.8,
                )
                if metric == "bler":
                    ax.fill_between(
                        x,
                        [r["bler_ci95_low"] for r in rows],
                        [r["bler_ci95_high"] for r in rows],
                        where=measured,
                        color=color,
                        alpha=0.10,
                        lw=0,
                    )
                    if np.any(~measured):
                        # Zero observed errors: plot the statistical upper bound, not a positive BLER estimate.
                        ax.scatter(
                            x[~measured],
                            [r["zero_error_upper95"] for r in rows if r["bler"] == 0],
                            marker="v",
                            facecolors="none",
                            edgecolors=color,
                            s=size,
                            lw=1.3,
                        )
                elif np.any(~measured):
                    # A log axis cannot show zero; x marks zero observed BER.
                    ax.scatter(
                        x[~measured],
                        np.full(np.count_nonzero(~measured), zero_ber_floor),
                        marker="x",
                        color=color,
                        s=size * 0.7,
                        lw=1.3,
                    )
            limits = (
                (zero_ber_floor * 0.53, ber_ceiling)
                if metric == "ber"
                else (bler_floor, 1.15)
            )
            padding = 0.04 if len(snrs) > 1 else 0.25
            ax.set(
                title=title,
                yscale="log",
                ylabel="Payload " + metric.upper(),
                xlabel=r"$E_b/N_0$ (dB, per payload bit)",
                xlim=(snrs[0] - padding, snrs[-1] + padding),
                ylim=limits,
            )
            ax.set_xticks(snrs)
            ax.xaxis.set_major_formatter(FuncFormatter(lambda value, pos: f"{value:g}"))
            ax.grid(which="major", color="#d9dfe3", alpha=0.8, lw=0.55)
        grid = np.linspace(snrs[0], snrs[-1], 200)
        axes[0].plot(
            grid, 0.5 * erfc(np.sqrt(10 ** (grid / 10))), ":", color="#40464a", lw=1.1
        )
        fraction = Fraction(rate).limit_denominator(1000000)
        fig.suptitle(
            f"Coding performance: A = {A} bits, coded R = {fraction}",
            fontsize=15,
            y=0.98,
        )
        handles = [
            Line2D([0], [0], color=c, marker=m, lw=1.6, ms=4.5, label=name)
            for name, c, m in zip(SCHEMES, colors, markers)
        ]
        fig.legend(
            handles=handles,
            loc="lower center",
            bbox_to_anchor=(0.5, 0.064),
            ncol=3,
            frameon=False,
            fontsize=11.5,
        )
        fig.text(
            0.5,
            0.018,
            sampling + ". Dotted: uncoded BER theory. x: zero observed BER. "
            "Open v: zero-block-error 95% upper bound.",
            ha="center",
            va="bottom",
            fontsize=9.5,
        )
        fig.subplots_adjust(left=0.09, right=0.985, bottom=0.27, top=0.84, wspace=0.28)
        for extension in ("png", "svg"):
            fig.savefig(output / ("demo1_BER_BLER." + extension), dpi=300)
        plt.close(fig)
