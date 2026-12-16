import torch
from tqdm import tqdm

from pathlib import Path
import numpy as np

from utils.perturbations import apply_corruption, attack_pgd

# CLIP normalizációs konstansok
CLIP_MEAN = torch.tensor([0.48145466, 0.4578275, 0.40821073])
CLIP_STD = torch.tensor([0.26862954, 0.26130258, 0.27577711])

def get_clip_normalization(device):
    mean = CLIP_MEAN.to(device).view(1, 3, 1, 1)
    std = CLIP_STD.to(device).view(1, 3, 1, 1)
    return mean, std

def clip_to_raw(images, mean, std):
    """
    Converts CLIP normalized images back to raw pixel space ([0 - 1]).
    """
    return torch.clamp((images * std) + mean, 0.0, 1.0)

def raw_to_clip(images, mean, std):
    """
    Converts raw images ([0 - 1 pixel space]) to CLIP normalized images.
    """
    return (images - mean) / std

def _unwrap_model(model):
    """
    Unwraps a model from DataParallel or DistributedDataParallel if it is wrapped.
    """
    return model.module if hasattr(model, "module") else model

def tcc_counterattack(model, images, eps=4/255, alpha=1/255, steps=2, beta=2.0, tau_treshold=0.2, return_tau=False):
    """
    Performs a counterattack on the input images.

    Args:
        model: CLIP or DataParallel(CLIP).
        images: CLIP normalized images -> [B, C, H, W].
        eps: L_inf maximum perturbation allowed (in pixel space).
        alpha: Step size for each iteration of the counterattack.
        steps: Number of iterations for the counterattack.
        beta: Scaling factor.
        tau_treshold: Threshold for the sensitivity score to determine if the counterattack should be applied.

    Returns:
        Counterattacked images in CLIP normalized space.
    """

    clip_model = _unwrap_model(model)
    device = images.device

    mean, std = get_clip_normalization(device)

    # Original, input images in raw pixel space: [0,1]
    original_raw = clip_to_raw(images, mean, std).detach()

    with torch.no_grad():
        # Compute the original embedding anchor
        original_anchor = clip_model.encode_image(images).detach()

    # 0th iteration: random noise within epsilon ball
    delta0 = torch.empty_like(original_raw).uniform_(-eps, eps)
    delta0 = torch.maximum(torch.minimum(delta0, 1.0 - original_raw), -original_raw).detach()  # 0.0 < original_raw + delta0 < 1.0

    # Compute the sensitivity score (tau) for each image
    with torch.no_grad():
        raw0 = (original_raw + delta0).clamp(0.0, 1.0)
        feature0 = clip_model.encode_image(raw_to_clip(raw0, mean, std)).detach()

        numerator = (feature0 - original_anchor).flatten(1).norm(p=2,dim=1)
        denominator = original_anchor.flatten(1).norm(p=2,dim=1).clamp_min(1e-12)  # Avoid division by zero
        tau = numerator / denominator

    continue_mask = tau < tau_treshold  # Only continue for images with tau below the threshold
    
    deltas = [delta0]
    delta = delta0.clone()

    with torch.enable_grad():
        for _ in range(steps):
            delta = delta.detach().requires_grad_(True)

            x_adv = (original_raw + delta).clamp(0.0, 1.0)
            features = clip_model.encode_image(raw_to_clip(x_adv, mean, std))

            # Maximize the L2 distance between the features of the Counter-Attacked and original images
            distances = (features - original_anchor).flatten(1).norm(p=2, dim=1)
            objective = distances.sum()  # Sum over the batch for a single scalar loss

            grad = torch.autograd.grad(objective, delta, only_inputs=True)[0]

            with torch.no_grad():
                delta_next = delta + alpha * grad.sign()

                # L_inf projection to ensure the perturbation is within the epsilon ball
                delta_next = torch.clamp(delta_next, -eps, eps)
                delta_next = torch.maximum(torch.minimum(delta_next, 1.0 - original_raw), -original_raw)  # Ensure within bounds [0,1], same as before

                # Only update deltas for images that meet the continue_mask condition
                mask = continue_mask.view(-1, 1, 1, 1)
                delta = torch.where(mask, delta_next, delta.detach())
                deltas.append(delta.detach())

    # Compute the weighted average of the deltas using a softmax weighting scheme
    weights = torch.softmax(torch.arange(steps + 1, device=device).float() * beta, dim=0)

    delta_final = torch.zeros_like(delta0)
    for weight, delta_i in zip(weights, deltas):
        delta_final += weight * delta_i

    x_final = (original_raw + delta_final).clamp(0.0, 1.0)
    corrected_images = raw_to_clip(x_final, mean, std)  # Return the final counterattacked images in CLIP normalized space

    # Over Tau threshold keep the images
    mask = continue_mask.view(-1, 1, 1, 1)
    corrected_images = torch.where(mask, corrected_images, images)
    
    if return_tau:
        return corrected_images, tau.detach()

    return corrected_images


def compute_tcc_features(dataloader, model, device, eps=4/255, alpha=1/255, steps=2, beta=2.0, tau_treshold=0.2, collect_tau=False, name=None, args=None, text_features_norm=None, is_id=True, is_attack=False):
    """
    Computes features for a dataset using the TCC counterattack.

    Args:
        dataloader: DataLoader for the dataset.
        model: CLIP or DataParallel(CLIP).
        device: Device to perform computations on.
        eps: L_inf maximum perturbation allowed (in pixel space).
        alpha: Step size for each iteration of the counterattack.
        steps: Number of iterations for the counterattack.
        beta: Scaling factor for the weighted average of deltas.
        tau_treshold: Threshold for the sensitivity score to determine if the counterattack should be applied.

    Returns:
        Normalized features of the counterattacked images.
    """
    clip_model = _unwrap_model(model)
    clip_model.eval()

    encoded_images = []
    all_labels = []
    all_taus = []

    for images, labels in tqdm(dataloader):
        images = images.to(device)
        labels = labels.to(device)

        # Adversarial attack on the images using PGD
        if is_attack:
            images  = attack_pgd(device, model, images, text_features_norm, labels=labels if is_id else None, eps=args.eps, alpha=args.alpha, iters=args.iters, is_id=is_id, random_start=args.random_start)
            # images = apply_corruption(device, images, args.corruption, args.severity)

        if collect_tau:
            corrected_images, tau = tcc_counterattack(clip_model, images, eps=eps, alpha=alpha, steps=steps, beta=beta, tau_treshold=tau_treshold, return_tau=True)
            all_taus.append(tau.cpu())
        else:
            corrected_images = tcc_counterattack(clip_model, images, eps=eps, alpha=alpha, steps=steps, beta=beta, tau_treshold=tau_treshold)

        with torch.no_grad():
            embeddings = clip_model.encode_image(corrected_images).half()
            embeddings = embeddings / embeddings.norm(dim=-1, keepdim=True).clamp(min=1e-12)  # Normalize features

        encoded_images.append(embeddings.cpu())
        all_labels.append(labels.cpu())

    features = torch.cat(encoded_images, dim=0)
    labels = torch.cat(all_labels, dim=0)

    # if collect_tau:
    #     tau_values = torch.cat(all_taus, dim=0).float()

    #     print("\n--- Dataset tau statistics ---")
    #     print(f"Number of images: {tau_values.numel()}")
    #     print(f"Mean:   {tau_values.mean().item():.6f}")
    #     print(f"Std:    {tau_values.std(unbiased=False).item():.6f}")
    #     print(f"Median: {tau_values.median().item():.6f}")
    #     print(f"Min:    {tau_values.min().item():.6f}")
    #     print(f"Max:    {tau_values.max().item():.6f}")
    #     print(f"P05:    {torch.quantile(tau_values, 0.05).item():.6f}")
    #     print(f"P25:    {torch.quantile(tau_values, 0.25).item():.6f}")
    #     print(f"P75:    {torch.quantile(tau_values, 0.75).item():.6f}")
    #     print(f"P95:    {torch.quantile(tau_values, 0.95).item():.6f}")

    #     save_dir = Path("CMA/CMA-OoDD/TTC_Tau_values")
    #     save_dir.mkdir(parents=True, exist_ok=True)

    #     save_path = save_dir / f"ADV1_tau_val_MOS_{name}.npy"

    #     np.save(save_path, tau_values.detach().cpu().numpy().astype(np.float32))
    #     print(f"Saved tau values to: {save_path}")
    #     print(f"Number of values saved: {tau_values.numel()}")

    #     return features, labels, tau_values

    return features, labels