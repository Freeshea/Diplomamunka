import numpy as np
import matplotlib.pyplot as plt

PATH = "CMA/CMA-OoDD/Images/atacplt"

def vis_th(consistency, name):
    plt.figure(figsize=(10,6))

    plt.hist(
        consistency.numpy(),
        bins=100,
        alpha=0.8
    )

    plt.xlabel("Tau consistency")
    plt.ylabel("Number of samples")
    plt.title(f"ATAC consistency distribution -ADV- {name}")

    plt.grid(alpha=0.3)
    plt.savefig(f"{PATH}/atac_cons_adv_{name}.png", dpi=300)
    print(f"Plot saved to {PATH}")