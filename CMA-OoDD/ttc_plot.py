import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.metrics import roc_curve, roc_auc_score

EPS = 1

DATA_DIR = Path(f"CMA/CMA-OoDD/TTC_Tau_values/{EPS}")
OUTPUT_DIR = Path("CMA/CMA-OoDD/Images/TTC_Tau")

ID_DATASETS = ["ImageNet"] # CIFAR-10 (ID) is also named ImageNet

OOD_DATASETS = [
    # "iNaturalist",
    # "SUN",
    # "Places",
    # "Textures",
    # "NINCO",
    # "OpenImage-O",
    # "SSB-Hard",
    # "OpenImage-O"
    "CIFAR-100",
    "TinyImageNet",
    "MNIST",
    "SVHN",
    "Textures",
    "Places365"
]

def load_tau_values(dataset_names):
    clean_values = []
    adv_values = []

    for dataset in dataset_names:
        clean_path = DATA_DIR / f"CLEAN{EPS}_tau_val_cifar10_{dataset}.npy"
        adv_path = DATA_DIR / f"ADV{EPS}_tau_val_cifar10_{dataset}.npy"

        if not clean_path.exists():
            print(f"Missing clean file: {clean_path}")
            continue

        if not adv_path.exists():
            print(f"Missing adversarial file: {adv_path}")
            continue

        clean = np.asarray(np.load(clean_path)).ravel()
        adv = np.asarray(np.load(adv_path)).ravel()

        clean = clean[np.isfinite(clean)]
        adv = adv[np.isfinite(adv)]

        clean_values.append(clean)
        adv_values.append(adv)

        print(
            f"{dataset}: "
            f"clean={len(clean)}, adversarial={(len(adv))}"
        )

    if not clean_values:
        raise ValueError("Could not load clean tau values.")

    if not adv_values:
        raise ValueError("Could not load adv tau values.")

    return np.concatenate(clean_values), np.concatenate(adv_values)

id_clean, id_adv = load_tau_values(ID_DATASETS)
ood_clean, ood_adv = load_tau_values(OOD_DATASETS)

print("\n Summary:")
print(f"ID clean: {len(id_clean)}")
print(f"ID adversarial: {len(id_adv)}")
print(f"OOD clean: {len(ood_clean)}")
print(f"OOD adversarial: {len(ood_adv)}")

def plot_comparison(clean, adv, title, filename):
    all_values = np.concatenate([clean, adv])

    bins = np.linspace(all_values.min(), all_values.max(), 61)

    # 0 = Clean, 1 = Adversarial
    y_true = np.concatenate([
        np.zeros(len(clean), dtype=int),
        np.ones(len(adv), dtype=int)
    ])

    fpr, tpr, thresholds = roc_curve(y_true, -all_values)

    # Youden-index
    youden = tpr - fpr
    best_idx = np.argmax(youden)

    tau_threshold = -thresholds[best_idx]
    best_tpr = tpr[best_idx]
    best_fpr = fpr[best_idx]
    best_j = youden[best_idx]
    auc = roc_auc_score(y_true, all_values)

    print(f"\n{title}")
    print("-" * 45)
    print(f"Optimal tau-threshold (Youden): {tau_threshold:.6f}")
    print(f"TPR / adversarial accuracy rate: {best_tpr:.4f}")
    print(f"FPR / clean false rate:  {best_fpr:.4f}")
    print(f"Youden-index: {best_j:.4f}")
    print(f"ROC-AUC: {auc:.4f}")

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    axes[0].hist(
        clean, bins=bins, density=True,
        alpha=0.6, label="Clean"
    )
    axes[0].hist(
        adv, bins=bins, density=True,
        alpha=0.6, label="Adversarial"
    )
    axes[0].axvline(
        tau_threshold,
        linestyle="--",
        linewidth=2,
        label=f"Youden threshold = {tau_threshold:.6f}"
    )
    axes[0].set_xlabel("τ")
    axes[0].set_ylabel("Density")
    axes[0].set_title("Tau-distributions")
    axes[0].legend()
    axes[0].grid(alpha=0.25)

    # ECDF
    for values, label in [
        (clean, "Clean"),
        (adv, "Adversarial")
    ]:
        sorted_values = np.sort(values)
        y = np.arange(1, len(sorted_values)+1) / len(sorted_values)
        axes[1].plot(sorted_values, y, label=label)

    axes[1].axvline(
        tau_threshold,
        linestyle="--",
        linewidth=2,
        label=f"Youden threshold = {tau_threshold:.6f}"
    )
    axes[1].set_xlabel("τ")
    axes[1].set_ylabel("Cumulative proportion")
    axes[1].set_title("Empirical CDF")
    axes[1].legend()
    axes[1].grid(alpha=0.25)

    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / filename, dpi=300, bbox_inches="tight")
    print(f"{filename} saved.")

plot_comparison(
    id_clean,
    id_adv,
    f"CIFAR-10 ID data: Clean vs. Adv with eps: {EPS}",
    f"CIFAR10_ID_{EPS}.png"
)

plot_comparison(
    ood_clean,
    ood_adv,
    f"CIFAR-10 OOD data: Clean vs. Adv with eps: {EPS}",
    f"CIFAR10_OOD_{EPS}.png"
)
