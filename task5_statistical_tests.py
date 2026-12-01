from __future__ import annotations
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import binomtest

DATA_PATH = Path("dataset_multimodal/multimodal_data.npz")
PROBS_PATH = Path("results/ensemble_probs.npz")
TF_PROBS_PATH = Path("results/two_factor_probs.npz")
RESULTS_DIR = Path("results")


def paired_bootstrap_ci(y_true: np.ndarray, p_a: np.ndarray, p_b: np.ndarray, n_boot: int = 2000, seed: int = 42):
    rng = np.random.default_rng(seed)
    n = len(y_true)
    diffs = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        diffs[b] = float((p_b[idx] == y_true[idx]).mean() - (p_a[idx] == y_true[idx]).mean())
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return float(diffs.mean()), float(lo), float(hi), diffs


def mcnemar_exact_test(y_true: np.ndarray, p_a: np.ndarray, p_b: np.ndarray):
    corr_a = p_a == y_true
    corr_b = p_b == y_true
    n01 = int((~corr_a & corr_b).sum())
    n10 = int((corr_a & ~corr_b).sum())
    n_disc = n01 + n10
    p_val = float(binomtest(min(n01, n10), max(n_disc, 1), 0.5, alternative="two-sided").pvalue) if n_disc > 0 else 1.0
    return n01, n10, p_val


if __name__ == "__main__":
    data = np.load(DATA_PATH)
    probs = np.load(PROBS_PATH)
    tf = np.load(TF_PROBS_PATH)

    y_te = data["y_te"]
    P_val, P_te = probs["P_val"], probs["P_te"]
    y_val = data["y_val"]

    from sklearn.linear_model import LogisticRegression
    Z_val = P_val.transpose(1, 0, 2).reshape(P_val.shape[1], -1)
    Z_te = P_te.transpose(1, 0, 2).reshape(P_te.shape[1], -1)
    stack_pred = LogisticRegression(max_iter=2000, C=1.0, random_state=42).fit(Z_val, y_val).predict(Z_te)

    pred_single = tf["p_single_te"].argmax(1)
    pred_ens = tf["p_vis_te"].argmax(1)
    pred_prod = tf["p_prod_te"].argmax(1)
    pred_meta = tf["p_meta_te"].argmax(1)

    pairs = [
        ("1. Одинична RGB -> Ансамбль RGB (5 мереж)", pred_single, pred_ens),
        ("2. Ансамбль RGB -> Стекінг (5 мереж)", pred_ens, stack_pred),
        ("3. Ансамбль RGB -> Двофакторна (добуток)", pred_ens, pred_prod),
        ("4. Ансамбль RGB -> Двофакторна (метамодель)", pred_ens, pred_meta),
    ]

    rows = []
    boot_samples = []
    for name, pa, pb in pairs:
        mean_d, lo, hi, diffs = paired_bootstrap_ci(y_te, pa, pb, n_boot=2000, seed=42)
        n01, n10, p_val = mcnemar_exact_test(y_te, pa, pb)
        boot_samples.append((name, mean_d, lo, hi))
        rows.append({
            "Comparison (A -> B)": name,
            "Delta_Acc": round(mean_d, 4),
            "95%_CI": f"[{lo:+.4f}, {hi:+.4f}]",
            "n01_fixed": n01,
            "n10_broken": n10,
            "McNemar_p": f"{p_val:.2e}" if p_val < 1e-4 else f"{p_val:.4f}",
            "Significant (p<0.05)": "Так" if p_val < 0.05 else "Ні",
        })

    df_stats = pd.DataFrame(rows)
    df_stats.to_csv(RESULTS_DIR / "task5_statistical_tests.csv", index=False)

    fig, ax = plt.subplots(figsize=(9.5, 4.4))
    y_pos = np.arange(len(boot_samples))
    for i, (lbl, m_d, lo, hi) in enumerate(boot_samples):
        col = "#d62728" if lo > 0 else "#1f77b4"
        ax.errorbar(m_d, i, xerr=[[m_d - lo], [hi - m_d]], fmt="o", color=col, ecolor=col, elinewidth=2.5, capsize=5, markersize=7)
        ax.text(hi + 0.012, i, f"{m_d:+.3f} [{lo:+.3f}, {hi:+.3f}]", va="center", fontsize=8.5)

    ax.axvline(0.0, color="black", linestyle="--", linewidth=1.2, label="Нульовий ефект (Δ = 0)")
    ax.set_yticks(y_pos)
    ax.set_yticklabels([b[0] for b in boot_samples], fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel("Приріст точності Δ Accuracy (95% довірчий інтервал бутстрепу)")
    ax.set_xlim(-0.08, 0.56)
    ax.set_title("Статистична значущість приросту якості (парний бутстреп, N=2000)")
    ax.grid(True, axis="x", alpha=0.3)
    ax.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "task5_bootstrap_ci_chart.png", dpi=150)
    plt.close()

    print("=== Завдання 5. Статистична перевірка приросту (парний бутстреп та тест Мак-Немара) ===")
    print(df_stats.to_string(index=False))