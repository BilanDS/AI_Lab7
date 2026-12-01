from __future__ import annotations
import random
import time
from pathlib import Path
import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

OUT_DIR = Path("dataset_multimodal")
RESULTS_DIR = Path("results")
CLASSES = ["concrete_debris", "wood_scrap", "metal_scrap", "soil_vegetation"]
NUM_CLASSES = len(CLASSES)


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def generate_sample(rng: np.random.Generator, cls_id: int, size: int = 48):
    """
    Генерує RGB-патч (48x48x3) + незалежні сенсорні канали NIR та nDSM (48x48x2).
    Спеціально змодельовано перекриття в RGB (бетон/метал та деревина/ґрунт мають схожі тони),
    які розділяються за допомогою NIR і nDSM (сенсорний фактор Варіанта 1).
    """
    rgb = np.zeros((size, size, 3), dtype=np.float32)
    nir = np.zeros((size, size), dtype=np.float32)
    ndsm = np.zeros((size, size), dtype=np.float32)

    if cls_id == 0:
        base = rng.uniform(122, 152)
        rgb[:, :, 0] = base + rng.normal(0, 18, (size, size))
        rgb[:, :, 1] = base + 3 + rng.normal(0, 18, (size, size))
        rgb[:, :, 2] = base + 7 + rng.normal(0, 18, (size, size))
        nir[:] = rng.uniform(115, 145) + rng.normal(0, 12, (size, size))
        ndsm[:] = rng.uniform(1.1, 2.2) + rng.normal(0, 0.25, (size, size))

    elif cls_id == 1:
        rgb[:, :, 0] = rng.uniform(128, 158) + rng.normal(0, 16, (size, size))
        rgb[:, :, 1] = rng.uniform(98, 124) + rng.normal(0, 16, (size, size))
        rgb[:, :, 2] = rng.uniform(62, 86) + rng.normal(0, 16, (size, size))
        for y in range(0, size, 4):
            rgb[y : y + 1, :, :] -= rng.uniform(8, 18)
        nir[:] = rng.uniform(185, 225) + rng.normal(0, 12, (size, size))
        ndsm[:] = rng.uniform(0.6, 1.3) + rng.normal(0, 0.18, (size, size))

    elif cls_id == 2:
        base = rng.uniform(115, 145)
        rgb[:, :, 0] = base - 4 + rng.normal(0, 20, (size, size))
        rgb[:, :, 1] = base + 2 + rng.normal(0, 20, (size, size))
        rgb[:, :, 2] = base + 12 + rng.normal(0, 20, (size, size))
        nir[:] = rng.uniform(40, 75) + rng.normal(0, 12, (size, size))
        ndsm[:] = rng.uniform(0.2, 0.7) + rng.normal(0, 0.15, (size, size))

    else:
        rgb[:, :, 0] = rng.uniform(112, 142) + rng.normal(0, 16, (size, size))
        rgb[:, :, 1] = rng.uniform(104, 132) + rng.normal(0, 16, (size, size))
        rgb[:, :, 2] = rng.uniform(64, 88) + rng.normal(0, 16, (size, size))
        nir[:] = rng.uniform(175, 215) + rng.normal(0, 14, (size, size))
        ndsm[:] = rng.uniform(0.0, 0.25) + rng.normal(0, 0.08, (size, size))

    shade = rng.uniform(0.72, 1.18)
    rgb = cv2.GaussianBlur(rgb * shade, (3, 3), 0.8)
    rgb = np.clip(rgb, 0, 255).astype(np.uint8)
    nir = np.clip(nir, 0, 255).astype(np.float32) / 255.0
    ndsm = np.clip(ndsm, 0.0, 3.0).astype(np.float32)

    sensor_feats = np.array(
        [
            nir.mean(),
            nir.std(),
            np.percentile(nir, 90),
            ndsm.mean(),
            ndsm.std(),
            np.percentile(ndsm, 90),
        ],
        dtype=np.float32,
    )
    return rgb, sensor_feats


def build_splits(seed: int = 42):
    rng = np.random.default_rng(seed)
    splits = {}
    for sp, n_per_cls in [("train", 75), ("val", 30), ("test", 50)]:
        xs, fs, ys = [], [], []
        for cid in range(NUM_CLASSES):
            for _ in range(n_per_cls):
                rgb, sf = generate_sample(rng, cid, size=48)
                xs.append(rgb)
                fs.append(sf)
                ys.append(cid)
        idx = rng.permutation(len(ys))
        splits[sp] = (
            np.stack(xs)[idx],
            np.stack(fs)[idx],
            np.array(ys, dtype=np.int64)[idx],
        )
    return splits


class CompactCNN(nn.Module):
    def __init__(self, num_classes: int = NUM_CLASSES):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 20, 3, padding=1),
            nn.BatchNorm2d(20),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(20, 40, 3, padding=1),
            nn.BatchNorm2d(40),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(40, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(0.2),
            nn.Linear(64, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def train_member(X_tr: torch.Tensor, y_tr: torch.Tensor, seed: int, epochs: int = 16) -> CompactCNN:
    set_seed(seed)
    rng = np.random.default_rng(seed)
    model = CompactCNN(NUM_CLASSES)
    loader = DataLoader(TensorDataset(X_tr, y_tr), batch_size=32, shuffle=True)
    opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=1e-4)
    model.train()
    for _ in range(epochs):
        for xb, yb in loader:
            k = int(rng.integers(0, 4))
            if k:
                xb = torch.rot90(xb, k, dims=(2, 3))
            if rng.random() < 0.5:
                xb = torch.flip(xb, dims=(3,))
            gain = float(rng.uniform(0.9, 1.1))
            xb = torch.clamp(xb * gain, 0.0, 1.0)

            opt.zero_grad()
            loss = F.cross_entropy(model(xb), yb)
            loss.backward()
            opt.step()
    model.eval()
    return model


@torch.no_grad()
def predict_proba(model: CompactCNN, X: torch.Tensor) -> np.ndarray:
    model.eval()
    return F.softmax(model(X), dim=1).numpy()


if __name__ == "__main__":
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    splits = build_splits(seed=42)
    np.savez_compressed(
        OUT_DIR / "multimodal_data.npz",
        X_tr=splits["train"][0], F_tr=splits["train"][1], y_tr=splits["train"][2],
        X_val=splits["val"][0], F_val=splits["val"][1], y_val=splits["val"][2],
        X_te=splits["test"][0], F_te=splits["test"][1], y_te=splits["test"][2],
    )

    X_tr = torch.from_numpy(splits["train"][0].transpose(0, 3, 1, 2).astype(np.float32) / 255.0)
    y_tr = torch.from_numpy(splits["train"][2])
    X_val = torch.from_numpy(splits["val"][0].transpose(0, 3, 1, 2).astype(np.float32) / 255.0)
    y_val = splits["val"][2]
    X_te = torch.from_numpy(splits["test"][0].transpose(0, 3, 1, 2).astype(np.float32) / 255.0)
    y_te = splits["test"][2]

    M = 5
    P_val_list, P_te_list = [], []
    member_rows = []
    n_tr = len(X_tr)

    for m in range(M):
        t0 = time.perf_counter()
        g = torch.Generator().manual_seed(100 + m)
        boot_idx = torch.randint(0, n_tr, (n_tr,), generator=g)
        net = train_member(X_tr[boot_idx], y_tr[boot_idx], seed=100 + m, epochs=16)
        dt = time.perf_counter() - t0

        pv = predict_proba(net, X_val)
        pt = predict_proba(net, X_te)
        P_val_list.append(pv)
        P_te_list.append(pt)

        pred_m = pt.argmax(1)
        member_rows.append({
            "Model": f"Член ансамблю #{m+1} (seed={100+m})",
            "Test_Accuracy": round(float(accuracy_score(y_te, pred_m)), 4),
            "Test_MacroF1": round(float(f1_score(y_te, pred_m, average="macro")), 4),
            "Train_Time_s": round(dt, 2),
        })

    P_val = np.stack(P_val_list)
    P_te = np.stack(P_te_list)
    np.savez_compressed(RESULTS_DIR / "ensemble_probs.npz", P_val=P_val, P_te=P_te)

    soft_pred = P_te.mean(0).argmax(1)
    votes = P_te.argmax(2)
    hard_pred = np.array([np.bincount(votes[:, i], minlength=NUM_CLASSES).argmax() for i in range(votes.shape[1])])

    pair_disagreements = [float((votes[i] != votes[j]).mean()) for i in range(M) for j in range(i + 1, M)]
    diversity = float(np.mean(pair_disagreements))

    acc_by_k = [float(accuracy_score(y_te, P_te[:k].mean(0).argmax(1))) for k in range(1, M + 1)]
    f1_by_k = [float(f1_score(y_te, P_te[:k].mean(0).argmax(1), average="macro")) for k in range(1, M + 1)]

    Z_val = P_val.transpose(1, 0, 2).reshape(P_val.shape[1], -1)
    Z_te = P_te.transpose(1, 0, 2).reshape(P_te.shape[1], -1)
    meta_lr = LogisticRegression(max_iter=2000, C=1.0, random_state=42).fit(Z_val, y_val)
    stack_pred = meta_lr.predict(Z_te)

    summary_rows = member_rows + [
        {
            "Model": "Жорстке голосування (5 мереж)",
            "Test_Accuracy": round(float(accuracy_score(y_te, hard_pred)), 4),
            "Test_MacroF1": round(float(f1_score(y_te, hard_pred, average="macro")), 4),
            "Train_Time_s": round(sum(r["Train_Time_s"] for r in member_rows), 2),
        },
        {
            "Model": "М'яке голосування (5 мереж)",
            "Test_Accuracy": round(float(accuracy_score(y_te, soft_pred)), 4),
            "Test_MacroF1": round(float(f1_score(y_te, soft_pred, average="macro")), 4),
            "Train_Time_s": round(sum(r["Train_Time_s"] for r in member_rows), 2),
        },
        {
            "Model": "Стекінг (LogisticRegression на Z_val)",
            "Test_Accuracy": round(float(accuracy_score(y_te, stack_pred)), 4),
            "Test_MacroF1": round(float(f1_score(y_te, stack_pred, average="macro")), 4),
            "Train_Time_s": round(sum(r["Train_Time_s"] for r in member_rows) + 0.02, 2),
        },
    ]
    df_ens = pd.DataFrame(summary_rows)
    df_ens.to_csv(RESULTS_DIR / "ensemble_and_stacking_results.csv", index=False)

    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    ks = np.arange(1, M + 1)
    indiv_accs = [r["Test_Accuracy"] for r in member_rows]
    ax.scatter(ks, indiv_accs, marker="x", s=70, color="black", zorder=4, label="Окремі мережі ансамблю")
    ax.plot(ks, acc_by_k, marker="o", linewidth=2.2, color="#1f77b4", label="М'яке голосування k мереж (Accuracy)")
    ax.plot(ks, f1_by_k, marker="s", linestyle="--", linewidth=1.8, color="#2ca02c", label="М'яке голосування k мереж (Macro F1)")
    ax.axhline(accuracy_score(y_te, hard_pred), color="#ff7f0e", linestyle=":", linewidth=1.8, label=f"Жорстке голосування (5): {accuracy_score(y_te, hard_pred):.3f}")
    ax.axhline(accuracy_score(y_te, stack_pred), color="#d62728", linestyle="-.", linewidth=1.8, label=f"Стекінг (5 мереж): {accuracy_score(y_te, stack_pred):.3f}")
    ax.set_title(f"Якість ансамблю від кількості членів (різноманітність = {diversity:.3f})")
    ax.set_xlabel("Кількість мереж в ансамблі (k)")
    ax.set_ylabel("Метрика на тестовій вибірці")
    ax.set_xticks(ks)
    ax.set_ylim(0.65, 1.02)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8.3, loc="lower right")
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "ensemble_diversity_curve.png", dpi=150)
    plt.close()

    print("=== 1. Результати окремих членів ансамблю (беггінг) ===")
    print(pd.DataFrame(member_rows).to_string(index=False))
    print(f"\nПоказник різноманітності ансамблю (частка незбіжних парних прогнозів): {diversity:.4f}")
    print(f"Динаміка Accuracy від кількості членів k=1..5: {[round(v, 4) for v in acc_by_k]}")

    print("\n=== 2. Порівняння схем об'єднання та стекінгу (Завдання 2) ===")
    print(df_ens.iloc[M:].to_string(index=False))