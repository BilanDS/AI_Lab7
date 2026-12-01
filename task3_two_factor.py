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
PROBS_PATH = Path("results/ensemble_probs.npz")
RESULTS_DIR = Path("results")

if __name__ == "__main__":
    data = np.load(DATA_PATH)
    probs = np.load(PROBS_PATH)

    F_tr, y_tr = data["F_tr"], data["y_tr"]
    F_val, y_val = data["F_val"], data["y_val"]
    F_te, y_te = data["F_te"], data["y_te"]
    P_val, P_te = probs["P_val"], probs["P_te"]

    p_vis_val = P_val.mean(0)
    p_vis_te = P_te.mean(0)

    sensor_clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, random_state=42))
    sensor_clf.fit(F_tr, y_tr)
    p_sens_val = sensor_clf.predict_proba(F_val)
    p_sens_te = sensor_clf.predict_proba(F_te)

    alphas = np.linspace(0.1, 2.5, 25)
    val_accs = []
    best_alpha, best_val_acc = 1.0, -1.0
    for a in alphas:
        p_comb_v = p_vis_val * np.power(np.clip(p_sens_val, 1e-6, 1.0), a)
        acc_v = float(accuracy_score(y_val, p_comb_v.argmax(1)))
        val_accs.append(acc_v)
        if acc_v > best_val_acc:
            best_val_acc = acc_v
            best_alpha = float(a)

    p_prod_te = p_vis_te * np.power(np.clip(p_sens_te, 1e-6, 1.0), best_alpha)
    p_prod_te /= p_prod_te.sum(axis=1, keepdims=True)

    meta2 = LogisticRegression(max_iter=1000, random_state=42).fit(np.hstack([p_vis_val, p_sens_val]), y_val)
    p_meta_te = meta2.predict_proba(np.hstack([p_vis_te, p_sens_te]))

    np.savez_compressed(
        RESULTS_DIR / "two_factor_probs.npz",
        p_single_te=P_te[0],
        p_vis_te=p_vis_te,
        p_sens_te=p_sens_te,
        p_prod_te=p_prod_te,
        p_meta_te=p_meta_te,
        best_alpha=np.array([best_alpha]),
    )

    rows = [
        {"Model": "Фактор 1: лише RGB-ансамбль (5 мереж)", "Val_Acc": round(float(accuracy_score(y_val, p_vis_val.argmax(1))), 4), "Test_Acc": round(float(accuracy_score(y_te, p_vis_te.argmax(1))), 4), "Test_MacroF1": round(float(f1_score(y_te, p_vis_te.argmax(1), average="macro")), 4)},
        {"Model": "Фактор 2: лише сенсорні статистики (NIR + nDSM)", "Val_Acc": round(float(accuracy_score(y_val, p_sens_val.argmax(1))), 4), "Test_Acc": round(float(accuracy_score(y_te, p_sens_te.argmax(1))), 4), "Test_MacroF1": round(float(f1_score(y_te, p_sens_te.argmax(1), average="macro")), 4)},
        {"Model": f"Двофакторна (добуток ймовірностей, alpha={best_alpha:.2f})", "Val_Acc": round(best_val_acc, 4), "Test_Acc": round(float(accuracy_score(y_te, p_prod_te.argmax(1))), 4), "Test_MacroF1": round(float(f1_score(y_te, p_prod_te.argmax(1), average="macro")), 4)},
        {"Model": "Двофакторна (метамодель LogisticRegression)", "Val_Acc": round(float(accuracy_score(y_val, meta2.predict(np.hstack([p_vis_val, p_sens_val])))), 4), "Test_Acc": round(float(accuracy_score(y_te, p_meta_te.argmax(1))), 4), "Test_MacroF1": round(float(f1_score(y_te, p_meta_te.argmax(1), average="macro")), 4)},
    ]
    df_t3 = pd.DataFrame(rows)
    df_t3.to_csv(RESULTS_DIR / "task3_two_factor.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))
    axes[0].plot(alphas, val_accs, marker="o", linewidth=2, color="#1f77b4")
    axes[0].axvline(best_alpha, color="#d62728", linestyle="--", label=f"Оптимальне alpha = {best_alpha:.2f}")
    axes[0].set_title("Підбір ваги сенсорного фактора alpha (val)")
    axes[0].set_xlabel("Показник степеня alpha")
    axes[0].set_ylabel("Validation Accuracy")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    short_names = ["RGB-ансамбль", "NIR + nDSM", "Двофакторна\n(добуток)", "Двофакторна\n(метамодель)"]
    x = np.arange(len(short_names))
    w = 0.35
    axes[1].bar(x - w / 2, df_t3["Test_Acc"], width=w, color="#fc8d62", label="Test Accuracy")
    axes[1].bar(x + w / 2, df_t3["Test_MacroF1"], width=w, color="#66c2a5", label="Test Macro F1")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(short_names, fontsize=8.5)
    axes[1].set_ylim(0.45, 1.08)
    axes[1].set_title("Порівняння окремих факторів та двофакторної моделі")
    axes[1].grid(True, axis="y", alpha=0.3)
    axes[1].legend(fontsize=8.5, loc="lower right")
    for i, r in df_t3.iterrows():
        axes[1].text(i - w / 2, r["Test_Acc"] + 0.012, f"{r['Test_Acc']:.3f}", ha="center", fontsize=8)
        axes[1].text(i + w / 2, r["Test_MacroF1"] + 0.012, f"{r['Test_MacroF1']:.3f}", ha="center", fontsize=8)

    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "task3_two_factor_chart.png", dpi=150)
    plt.close()

    print("=== Завдання 3. Двофакторна модель (RGB-ансамбль + сенсорні статистики NIR/nDSM) ===")
    print(df_t3.to_string(index=False))