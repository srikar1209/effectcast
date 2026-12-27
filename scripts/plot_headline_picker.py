"""
Stage 9 chart: clear winners picked by each method, on the locked test and the holdout.

Run:  python scripts/plot_headline_picker.py      (after evaluate_headline_picker.py and evaluate_embedding_picker.py)
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUT = Path("outputs")


def main():
    d8 = pd.read_csv(OUT / "headline_picker_results.csv").query("subset == 'all'")
    d9 = pd.read_csv(OUT / "embedding_picker_results.csv")
    rows = []
    for ds in ["Confirmatory", "Holdout"]:
        r8 = d8[d8.dataset == ds].set_index("method").clear_acc
        r9 = d9[d9.dataset == ds].set_index("method").clear_acc
        rows.append([ds, r8["Coin flip"], r8["Longer headline wins"], r8["Older headline wins"],
                     r8["Text model (no LLM)"], r9["Text model + embeddings"]])
    T = pd.DataFrame(rows, columns=["dataset", "Coin flip", "Longer\nwins", "Older\nwins",
                                    "Text model", "Text model\n+ embeddings"]).set_index("dataset")
    colors = ["#c8ccd2", "#c8ccd2", "#e6a23c", "#7fb0ea", "#2a78d6"]
    fig, ax = plt.subplots(figsize=(9, 4.4))
    x = np.arange(len(T.columns))
    for i, (ds, alpha) in enumerate([("Confirmatory", 1.0), ("Holdout", 0.55)]):
        xx = x + (i - 0.5) * 0.38
        ax.bar(xx, 100 * T.loc[ds], width=0.36, color=colors, alpha=alpha, edgecolor="white", linewidth=1.5)
        for a, v in zip(xx, T.loc[ds]):
            ax.text(a, 100 * v + 0.6, f"{100 * v:.1f}", ha="center", fontsize=8)
    ax.axhline(50, color="black", lw=0.8, ls=":")
    ax.set_xticks(x, T.columns)
    ax.set(ylim=(40, 82), ylabel="% of clear winners picked correctly",
           title="Picking the winning headline before launch, no LLM\n"
                 "(solid: locked test, 6,498 tests; light: holdout, 1,403 tests)")
    fig.tight_layout()
    fig.savefig(OUT / "fig_winner_embed.png", dpi=130)
    T.to_csv(OUT / "headline_picker_summary.csv")
    print(T.round(4).to_string())


if __name__ == "__main__":
    main()
