"""Replay BTCUSDT futures returns alongside a hypothetical sale."""
import hashlib
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from cascade_loop import simulate

ROOT = Path(__file__).resolve().parent
ARCHIVE = ROOT / "mark-BTCUSDT-1m-2025-02.zip"


def load_windows():
    expected = Path(str(ARCHIVE) + ".CHECKSUM").read_text().split()[0]
    if hashlib.sha256(ARCHIVE.read_bytes()).hexdigest() != expected:
        raise ValueError("Archive checksum mismatch")
    data = pd.read_csv(ARCHIVE)
    times = pd.date_range("2025-02-01", "2025-03-01", inclusive="left",
                          freq="min", tz="UTC")
    if not pd.DatetimeIndex(pd.to_datetime(data.open_time, unit="ms", utc=True)).equals(times):
        raise ValueError("Unexpected timestamps or missing minutes")
    prices = np.r_[data.open.iloc[0], data.close.to_numpy()]
    if not np.isfinite(prices).all() or (prices <= 0).any():
        raise ValueError("Invalid price")
    return times[::30], np.diff(np.log(prices)).reshape(-1, 30)


def experiment():
    starts, windows = load_windows()
    rows = []
    for size in (0, .04, .045, .05, .055, .06, .08, .10):
        for seed, (start, moves) in enumerate(zip(starts, windows)):
            off, _ = simulate(False, seed, size, minute_returns=moves)
            on, count = simulate(True, seed, size, minute_returns=moves)
            # Largest loss from entry, not the final loss after possible recovery.
            baseline, loss = -np.expm1([min(off), min(on)])
            ratio = loss / baseline if baseline > 0 else np.nan
            rows.append((size, start, baseline, loss, ratio, count))
    runs = pd.DataFrame(rows, columns=["sale", "utc", "off_loss", "on_loss",
                                       "amplification", "liquidated"])
    runs.to_csv(ROOT / "runs.csv", index=False)
    runs["cascade"] = (runs.amplification > 1.5).where(runs.amplification.notna()).astype(float)
    summary = runs.groupby("sale").agg(valid=("cascade", "count"),
                                        cascade_share=("cascade", "mean"),
                                        mean_liquidated=("liquidated", "mean"),
                                        off_loss=("off_loss", "mean"),
                                        on_loss=("on_loss", "mean"))
    print(summary.to_string())
    summary.to_csv(ROOT / "summary.csv")
    fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
    x = summary.index[1:]
    ax.plot(x, 100*summary.cascade_share.loc[x], "o-", color="#006c72")
    ax.set(xlabel="Initial sale (model units)", ylabel="Windows with amplification > 1.5 (%)",
           title="BTCUSDT mark price   |   February 2025   |   1,344 half-hour windows",
           ylim=(-3, 103), xticks=x)
    ax.grid(axis="y", alpha=.25)
    fig.savefig(ROOT / "replay.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    experiment()
