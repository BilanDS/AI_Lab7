from __future__ import annotations
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

DATA_PATH = Path("dataset_multimodal/multimodal_data.npz")
TF_PROBS_PATH = Path("results/two_factor_probs.npz")
RESULTS_DIR = Path("results")

if __name__ == "__main__":
    data = np.load(DATA_PATH)
    tf = np.load(TF_PROBS_PATH)

    F_tr, y_tr = data["F_tr"], data["y_tr"]
    F_te, y_te = data["F_te"], data["y_te"]

    p_single_te = tf["p_single_te"]
    p_vis_te = tf["p_vis_te"]
    p_sens_te = tf["p_sens_te"]
    p_prod_te = tf["p_prod_te"]
    p_meta_te = tf["p_meta_te"]
    alpha = float(tf["best_alpha"][0])

    nir_clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, random_state=42)).fit(F_tr[:, :3], y_tr)
    ndsm_clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, random_state=42)).fit(F_tr[:, 3:], y_tr)

    p_nir_te = nir_clf.predict_proba(F_te[:, :3])
    p_ndsm_te = ndsm_clf.predict_proba(F_te[:, 3:])

    p_rgb_nir = p_vis_te * np.power(np.clip(p_nir_te, 1e-6, 1.0), alpha)
    p_rgb_ndsm = p_vis_te * np.power(np.clip(p_ndsm_te, 1e-6, 1.0), alpha)

    configs = [
        ("1. Одинична мережа RGB (без ансамблю і сенсорів)", p_single_te.argmax(1)),
        ("2. Ансамбль RGB (5 мереж, вилучено сенсори)", p_vis_te.argmax(1)),
        ("3. Лише канал NIR (вилучено RGB і nDSM)", p_nir_te.argmax(1)),
        ("4. Лише канал nDSM (вилучено RGB і NIR)", p_ndsm_te.argmax(1)),
        ("5. Двофакторна без nDSM (RGB-ансамбль + NIR)", p_rgb_nir.argmax(1)),
        ("6. Двофакторна без NIR (RGB-ансамбль + nDSM)", p_rgb_ndsm.argmax(1)),
        (f"7. Повна двофакторна (добуток, alpha={alpha:.2f})", p_prod_te.argmax(1)),
        ("8. Повна двофакторна (лінійна метамодель)", p_meta_te.argmax(1)),
    ]

    rows = []
    for name, pred in configs:
        rows.append({
            "Configuration": name,
            "Test_Accuracy": round(float(accuracy_score(y_te, pred)), 4),
            "Test_MacroF1": round(float(f1_score(y_te, pred, average="macro")), 4),
        })
    df_abl = pd.DataFrame(rows)
    df_abl.to_csv(RESULTS_DIR / "task4_ablation.csv", index=False)

    fig, ax = plt.subplots(figsize=(9.8, 5.0))
    y_pos = np.arange(len(df_abl))
    colors = ["#8da0cb", "#66c2a5", "#a6d854", "#ffd92f", "#e78ac3", "#e5c494", "#fc8d62", "#d62728"]
    bars = ax.barh(y_pos, df_abl["Test_Accuracy"], color=colors, height=0.62)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(df_abl["Configuration"], fontsize=8.8)
    ax.invert_yaxis()
    ax.set_xlabel("Test Accuracy")
    ax.set_xlim(0.45, 1.08)
    ax.set_title("Абляційне дослідження: внесок ансамблю, каналу NIR та висоти nDSM")
    ax.grid(True, axis="x", alpha=0.3)
    for bar, (_, r) in zip(bars, df_abl.iterrows()):
        ax.text(r["Test_Accuracy"] + 0.008, bar.get_y() + bar.get_height() / 2, f"{r['Test_Accuracy']:.4f} (F1={r['Test_MacroF1']:.3f})", va="center", fontsize=8.2)
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "task4_ablation_chart.png", dpi=150)
    plt.close()

    print("=== Завдання 4. Результати абляційного дослідження компонентів ===")
    print(df_abl.to_string(index=False))