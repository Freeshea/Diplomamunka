import argparse
import numpy as np
import torch
import random
from tqdm import tqdm
import json
import clip
from prompt import Prompt_classes
from utils.load_model import set_model_clip

from sklearn.decomposition import PCA
import matplotlib
import matplotlib.pyplot as plt
import seaborn as sns

device = "cuda" if torch.cuda.is_available() else "cpu"
path = "CMA/CMA-OoDD/Images/Prompt"

# Args
parser = argparse.ArgumentParser(description="Args for prompt embedding analysis")
parser.add_argument("--models", type=str, default="ViT-B/16")
parser.add_argument("--ckpt", type=str, default="CMA/ckpt/CMA-ckpt.pt")
parser.add_argument("--is-train", default=False, action="store_true")
args = parser.parse_args()

# Model load
print(f"Model load - Architecture: {args.models}")
model, _, preprocess = set_model_clip(args)
model.to(device)

prompts = ["", "The nice ", "A photo of a ", "A clear, focused image of a ", "This is a blurry picture of a ", "This is not a ", "The ugly ", "A good ", "."]

class_names, _ = Prompt_classes("imagenet")

all_embeddings = {}

# classes = [class_names[i] for i in random.sample(range(0, 1000), 12)]
classes = [class_names[i] for i in range(1, 13)]

for class_name in tqdm(classes, desc="Class processing", bar_format="{desc}: {n}/{total} done | {percentage:3.0f}% | [{elapsed}<{remaining}]"):
    # print(f"Generating prompts for \"{class_name}\" class..")
    prompt_texts = [f"{p}{class_name}" if p != "." else f"{class_name}." for p in prompts]
    texts_in = clip.tokenize(prompt_texts).to(device)

    with torch.no_grad():
        # Text embeds:
        id_texts = model.module.encode_text(texts_in).cpu()
        id_texts_norm = id_texts / id_texts.norm(dim=-1, keepdim=True)
        all_embeddings[class_name] = id_texts_norm

        # similarity = id_texts_norm @ id_texts_norm.T

        # Similarity
        # print(similarity)

        # mask = ~ torch.eye(similarity.shape[0], dtype=torch.bool, device=similarity.device)
        # min_value = similarity[mask].min()
        # min_index = torch.where((similarity == min_value) & mask)
        # print(min_index)
        # i = min_index[0][0].item()
        # j = min_index[1][0].item()

        # print(f"Minimum similarity: {min_value.item():.4f}")
        # print(f"Prompt 1: \"{prompt_texts[i]}\"")
        # print(f"Prompt 2: \"{prompt_texts[j]}\"")
        # print()


# all_embeddings_tensor = torch.stack([all_embeddings[class_name] for class_name in class_names]).to(device) # 1000 x 9 x 512
# print(f"all_embeddings_tensor.shape: {all_embeddings_tensor.shape}")

# reference_prompt = all_embeddings_tensor[:, 0, :] # 1000 x 512
# q_prompts = all_embeddings_tensor[:, 1:, :] # 1000 x 8 x 512

# similarities = (reference_prompt.unsqueeze(1) * q_prompts).sum(dim=2) # 1000 x 8
# similarities_np = similarities.cpu().numpy()

# means = similarities.mean(dim=0)
# stds = similarities.std(dim=0, unbiased=False)
# maxs = similarities.amax(dim=0)
# mins = similarities.amin(dim=0)

# result = {
#     f"{prompts[i+1]}" : {
#         "mean": means[i].item(),
#         "std": stds[i].item(),
#         "max": maxs[i].item(),
#         "min": mins[i].item()
#     }
#     for i in range(8)
# }

# # for key, value in result.items():
# #     print(f"{key}: {value}")
# print(json.dumps(result, indent=4))

# means_np = means.cpu().numpy()
prompt_labels = [
    "<class>",
    "The nice <class>",
    "A photo of a <class>",
    "A clear, focused image of a <class>",
    "This is a blurry picture of a <class>",
    "This is not a <class>",
    "The ugly <class>",
    "A good <class>",
    "<class>."
]

# # Batch Matrix Multiplication -> all_e_t(1000 x 9 x 512) @ all_e_t(1000 x 512 x 9) = (1000 x 9 x 9)
# similarities_matrix = torch.bmm(all_embeddings_tensor, all_embeddings_tensor.transpose(1, 2))
# # print(f"similarities_matrix.shape: {similarities_matrix.shape}")

# mean_similarity = similarities_matrix.mean(dim=0) # az 1000 mátrix átlaga

# # print(f"mean_similarity.shape: {mean_similarity.shape}")
# print(f"mean_similarity: {mean_similarity}")


# Plot
# Heatmap
# plt.figure(figsize=(10,8))

# sns.heatmap(
#     mean_similarity.cpu().numpy(),
#     annot=True,
#     fmt=".4f",
#     xticklabels=prompt_labels,
#     yticklabels=prompt_labels,
#     vmax=1.0
# )
# plt.title("Mean prompt-prompt cosine similarity across ImageNet-1k (Clean model)")
# plt.xlabel("Prompt")
# plt.ylabel("Prompt")
# plt.xticks(rotation=45, ha="right")
# plt.yticks(rotation=0)
# plt.tight_layout()
# plt.savefig(f"{path}/prompt_heatmap_Clean.png", dpi=300)
# print(f"Plot saved to {path}")

# Boxplot
# plt.figure(figsize=(12,8))
# plt.boxplot(similarities_np, labels=prompt_labels)
# plt.scatter(range(1, len(means_np)+1), means_np, marker="o", label="Mean")
# plt.legend()
# plt.title("Prompt analysis - CMA")
# plt.xlabel("Prompt")
# plt.ylabel("Prompt embedding similarity to <class>")
# plt.xticks(rotation=45, ha="right")
# plt.ylim(0.90, 1.001)
# plt.grid(axis="y", alpha=0.3)
# plt.tight_layout()
# plt.savefig(f"{path}/prompt_boxplot.png", dpi=300)
# print(f"Plot saved to {path}")

# PCA
pca = PCA(n_components=2)
embeddings = torch.cat([all_embeddings[class_name] for class_name in classes], dim=0)
embeddings_2d = pca.fit_transform(embeddings.numpy())

plt.figure(figsize=(12, 9))

for idx, class_name in enumerate(classes):
    start_idx = idx * 9
    end_idx = start_idx + 9

    points = embeddings_2d[start_idx:end_idx]

    plt.scatter(
        embeddings_2d[start_idx:end_idx, 0],
        embeddings_2d[start_idx:end_idx, 1],
        label=class_name,
        s=50
    )

     # Prompt points connected within each class
    plt.plot(
        points[:, 0],
        points[:, 1],
        linestyle="--",
        alpha=0.4
    )

    # for p_idx, point in enumerate(points):
    #     plt.annotate(
    #         f"P{p_idx+1}",
    #         (point[0], point[1]),
    #         fontsize=8,
    #         xytext=(4, 4),
    #         textcoords="offset points"
    #     )

plt.xlabel("PC1")
plt.ylabel("PC2")
# plt.title(f"Prompt embeddings - {len(classes)} classes")
plt.legend(title="Classes", loc="upper left", bbox_to_anchor=(1.02, 1), fontsize=16, title_fontsize=18)
plt.grid(True, linestyle="--", alpha=0.4)
plt.tight_layout()

plt.savefig(f"{path}/prompt_scatter_connected_clean_{len(classes)}_classes.png", dpi=300)
print(f"Plot saved to {path}")