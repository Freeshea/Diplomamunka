import argparse
import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm
import gc
import random

import clip
from prompt import Prompt_classes
from utils.load_model import set_model_clip
from utils.loader import test_loader_MOS, test_loader_OpenOOD, test_loader_CIFAR10
from utils.metrics import get_measures
from utils.perturbations import compute_adversarial_features, apply_corruption
from utils.ttc import compute_tcc_features
from utils.tte import get_tte_image_features
from utils.cola import build_projection_basis, print_cola_info, project_features, get_residual_ratio
from utils.atac import get_atac_image_features

device = "cuda" if torch.cuda.is_available() else "cpu"

# Argumentumok
parser = argparse.ArgumentParser(description="Evaluates CLIP Out-of-distribution Detection")
parser.add_argument("--models", type=str, default="ViT-B/16")
parser.add_argument("--clip", type=str, default="openai")
parser.add_argument("--ckpt", type=str, default="CMA/ckpt/CMA-ckpt.pt")
parser.add_argument("--ood-dataset", type=str, default="iNaturalist")
parser.add_argument("--methods", type=str, default="flyp")
parser.add_argument("--benchmark", type=str, default="imagenet", choices=["imagenet", "cifar10"])
parser.add_argument("--prompt-name", type=str, default="The nice ")
parser.add_argument("--dir", type=str, default="CMA/CMA-OoDD/data_dir")
parser.add_argument("--bs", type=int, default=32)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--sim", type=int, default=1.0)
parser.add_argument("--is-train", default=False, action="store_true")
parser.add_argument("--loader", type=str, default="openood", choices=["mos", "openood"])
parser.add_argument("--attack", type=str, default="pgd", choices=["none", "fgsm", "pgd"])
parser.add_argument("--eps", type=float, default=8/255, help="L_inf attack budget in raw [0,1] pixel space")
parser.add_argument("--alpha", type=float, default=1/255, help="Step size for PGD attack in raw [0,1] pixel space")
parser.add_argument("--iters", type=int, default=10, help="Attack (PGD) iterations")
parser.add_argument("--random-start", default=False, action="store_true", help="Use random initialization inside the epsilon ball for PGD attack")
parser.add_argument("--corruption", type=str, default="none", choices=["none", "noise", "blur", "patch", "blackwhite"])
parser.add_argument("--severity", type=int, default=0, choices=[0, 1, 2, 3, 4, 5])
parser.add_argument("--ttc-eps", type=float, default=4/255, help="L_inf attack budget in raw [0,1] pixel space for TTC")
parser.add_argument("--ttc-tauth", type=float, default=0.076979, help="Tau threshold for the TTC counterattack")
parser.add_argument("--cola-rank", type=int, default=64, help="Number of SVD components to keep for COLA projection")
parser.add_argument("--cola-alpha", type=float, default=0.0, help="Residual component retention: 0=full projection, 1=no projection")
parser.add_argument("--atac-tau", type=float, default=0.85, help="Tau threshold for the ATAC cosine similarity consistency")
parser.add_argument("--atac-alpha", type=int, default=7, help="ATAC correction step size")
args = parser.parse_args()

# Modell betöltése
print(f"Model load! Architecture: {args.models}")
model, _, preprocess = set_model_clip(args)

# CIFAR-10 Benchmark
if args.benchmark == "cifar10":
    print("Setting up CIFAR-10 benchmark...")
    in_dataloader, out_dataloader = test_loader_CIFAR10(args, preprocess, device)

    ood_names = ["CIFAR-100", "TinyImageNet", "MNIST", "SVHN", "Textures", "Places365"]
    id_classes = 10
    class_names, _ = Prompt_classes("cifar10")

else: # ImageNet
    print("Setting up ImageNet benchmark...")
    id_classes = 1000
    class_names, _ = Prompt_classes("imagenet")
    if args.loader == "openood": # OpenOOD
        in_dataloader, out_dataloader = test_loader_OpenOOD(args, preprocess, device)
        ood_names = ["SSB-Hard", "NINCO", "iNaturalist", "Textures", "OpenImage-O"]

    else: # MOS
        in_dataloader, out_dataloader = test_loader_MOS(args, preprocess, device)
        ood_names = ["iNaturalist", "SUN", "Places", "Textures"]


print(f"Generating prompts for {id_classes} classes ...")
texts_in = clip.tokenize([f"{args.prompt_name}{c}" for c in class_names]).to(device)
print(f"Prompt used: \'{args.prompt_name}\'")

model.to(device)
model = model.eval()
print("Model loading finished !")

def set_seeds(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def compute_image_features(dataloader, model):
    encoded_images = []
    all_labels = []
    with torch.no_grad():
        for images, labels in tqdm(dataloader):
            images = images.to(device)
            # images = apply_corruption(device, images, args.corruption, args.severity)
            embeddings = model.module.encode_image(images).half().cpu()
            encoded_images.append(embeddings)
            all_labels.append(labels.cpu())

    features = torch.cat(encoded_images)
    final_labels = torch.cat(all_labels)
    return features / features.norm(dim=-1, keepdim=True), final_labels

def compute_uniformity_score(logits, temp=0.01):
    p = F.softmax(logits.float() / temp, dim=1)
    entropy = -torch.sum(p * torch.log(p + 1e-10), dim=1) # Shannon-entropy, bizonytalanság mértéke
    # Pl: Magabiztos predikció -> alacsony entrópia (nullához közel) -> Probably ID
    # Pl: Bizonytalan predikció -> magas entrópia (maximális entrópia) -> Probably OOD
    # Ezt negáljuk, hogy a probably ID esetén magasabb score legyen, OOD pedig alacsonyabb, mert így működik a metrics.py
    return (-entropy).numpy().reshape(-1, 1)


# Main logic
with torch.no_grad():
    set_seeds(args.seed)
    # print(f"Corruption: {args.corruption}, severity: {args.severity}")
    # print(f"Attack: {args.attack}, Epsilon: {args.eps}, Alpha: {args.alpha}, Iterations: {args.iters}, Random Start: {args.random_start}\n")
    # print(f"Tau epsilon: {args.ttc_eps}, threshold: {args.ttc_tauth}")

    # Szöveges jellemzők (ID) + normalizálás
    id_texts = model.module.encode_text(texts_in).half().cpu()
    id_texts_norm = id_texts / id_texts.norm(dim=-1, keepdim=True)
    id_texts_norm = id_texts_norm.to(device)

    # COLA SVD projection basis
    print(f"Building COLA projection basis with rank {args.cola_rank} ...")
    cola_basis = build_projection_basis(id_texts_norm, rank=args.cola_rank).to(device)

    # ID jellemzők és címkék kinyerése
    # ID Attack
    # id_features_norm, labels = compute_adversarial_features(args, device, in_dataloader, model, id_texts_norm, attack_type=args.attack, is_id=True)
    # ID Clean or Corrupted
    # id_features_norm, labels = compute_image_features(in_dataloader, model)
    # ID TTC
    # print("Applying TTC to ID images...")
    # id_features_norm, labels = compute_tcc_features(in_dataloader, model, device, eps=0.01568627, alpha=0.00392157, steps=3, beta=2.0, tau_treshold=args.ttc_tauth, collect_tau=False, name="ImageNet", args=args, text_features_norm=id_texts_norm, is_id=True, is_attack=False)
    # ID TTE
    print("Applying TTE to ID images...")
    id_features_norm, labels = get_tte_image_features(args, device, model, in_dataloader, transforms=["id","crop_tl","crop_tc","crop_tr","crop_bl","crop_bc","crop_br"], padding=4, text_features_norm=id_texts_norm, is_id=True, is_attack=True)
    # ID ATAC
    # id_features_norm, labels = get_atac_image_features(args, device, model, in_dataloader, alpha=args.atac_alpha, tau_threshold=args.atac_tau, name="ImageNet", text_features_norm=id_texts_norm, is_id=True, is_attack=True)

    # id_features_norm = id_features_norm.to(device)

    # COLA projection
    print(f"Applying COLA projection to ID features with alpha={args.cola_alpha} ...")
    id_features_norm = project_features(id_features_norm, cola_basis, alpha=args.cola_alpha, normalize=True)
    id_features_norm = id_features_norm.to(device)

    # Negatív labelek
    # print("Encoding negative labels...")
    n = np.load('CMA/CMA-OoDD/Neglabel/neg_label_10000.npy')
    neglabel_text_list = []
    for i in range(0, len(n), 512):
        batch_texts = n[i:i + 512]
        tokenized_batch = clip.tokenize([str(t) for t in batch_texts]).to(device)
        batch_features = model.module.encode_text(tokenized_batch).half().cpu()
        neglabel_text_list.append(batch_features)

    neg_text_norm = torch.cat(neglabel_text_list)
    neg_text_norm /= neg_text_norm.norm(dim=-1, keepdim=True)
    neg_text_norm = neg_text_norm.to(device)
    del neglabel_text_list
    gc.collect()


# print(f"Computing {args.benchmark} ID logits...")
# Logitok számítása CPU-n
id_logits = (id_features_norm @ id_texts_norm.T).cpu() # [50000 x 1000]
id_neg_logits = (id_features_norm @ neg_text_norm.T).cpu() # [50000 x 10000]

# Accuracy
acc = (id_logits.argmax(dim=1) == labels).sum().item()
print(f"ID Accuracy: {acc / len(labels)}")

# ID score
temp_concat = torch.cat([id_logits, id_neg_logits], dim=1).float() / 0.01 # [50000 x 11000]
id_cma_scores = F.softmax(temp_concat, dim=1)[:, :id_classes].sum(dim=1).numpy().reshape(-1, 1) # [50000 x 1] NegLabel score
id_mcm_scores = F.softmax(id_logits.float(), dim=1).max(dim=1)[0].numpy().reshape(-1, 1) # [50000 x 1] MCM score
id_uniform_scores = compute_uniformity_score(id_logits) # [50000 x 1] Uniformity score

#print(f"--- ID Scores ---")
#print(f"tempconcat shape: {temp_concat.shape}, id_cma_scores shape: {id_cma_scores.shape}, id_mcm_scores shape: {id_mcm_scores.shape}, id_uniform_scores shape: {id_uniform_scores.shape}")

del temp_concat, id_neg_logits, id_logits
gc.collect()

# OOD Ciklus
print("Processing OOD datasets...")
for name, loader in zip(ood_names, out_dataloader):
    print(f"\nEvaluating OOD: {name}")

    # OOD Jellemzők kiszámítása
    # OOD Attack
    # ood_features_norm, _ = compute_adversarial_features(args, device, loader, model, id_texts_norm, attack_type=args.attack, is_id=False)
    # OOD Clean - Corrupted
    # ood_features_norm, _ = compute_image_features(loader, model)
    # OOD TTC
    # print(f"Applying TTC to OOD images ({name})...")
    # ood_features_norm, _ = compute_tcc_features(loader, model, device, eps=0.01568627, alpha=0.00392157, steps=3, beta=2.0, tau_treshold=args.ttc_tauth, collect_tau=False, name=name, args=args, text_features_norm=id_texts_norm, is_id=False, is_attack=False)
    # OOD TTE
    print(f"Applying TTE to OOD images ({name})...")
    ood_features_norm, _ = get_tte_image_features(args, device, model, loader, transforms=["id","crop_tl","crop_tc","crop_tr","crop_bl","crop_bc","crop_br"], padding=4, text_features_norm=id_texts_norm, is_id=False, is_attack=True)
    # OOD ATAC
    # ood_features_norm, _ = get_atac_image_features(args, device, model, loader, alpha=args.atac_alpha, tau_threshold=args.atac_tau, name=name, text_features_norm=id_texts_norm, is_id=False, is_attack=True)

    # ood_features_norm = ood_features_norm.to(device)

    # COLA projection
    print(f"Applying COLA projection to {name} features with alpha={args.cola_alpha} ...")
    ood_features_norm = project_features(ood_features_norm, cola_basis, alpha=args.cola_alpha, normalize=True)
    ood_features_norm = ood_features_norm.to(device)

    # Logitok számítása
    ood_logits = (ood_features_norm @ id_texts_norm.T).cpu()
    ood_neg_logits = (ood_features_norm @ neg_text_norm.T).cpu()

    del ood_features_norm

    # OOD score
    temp_concat = torch.cat([ood_logits, ood_neg_logits], dim=1).float() / 0.01 #
    ood_cma_scores = F.softmax(temp_concat, dim=1)[:, :id_classes].sum(dim=1).numpy().reshape(-1, 1) # NegLabel score
    ood_mcm_scores = F.softmax(ood_logits.float(), dim=1).max(dim=1)[0].numpy().reshape(-1, 1) # MCM score
    ood_uniform_scores = compute_uniformity_score(ood_logits) # Uniformity score

    print(f"--- NegLabel results for {name} ---")
    print(get_measures(id_cma_scores, ood_cma_scores))

    print(f"--- MCM results for {name} ---")
    print(get_measures(id_mcm_scores, ood_mcm_scores))

    print(f"--- Negative Uniformity results for {name} ---")
    print(get_measures(id_uniform_scores, ood_uniform_scores))

    del temp_concat, ood_logits, ood_neg_logits
    gc.collect()

print("\nEvaluation Finished!")
