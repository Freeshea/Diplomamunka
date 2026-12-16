import torch
import torch.nn.functional as F
from tqdm import tqdm
from torchvision import transforms

import numpy as np

import matplotlib.pyplot as plt
from prompt import Prompt_classes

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

def visualize_perturbation(original_images, perturbed_images, og_pred, per_pred, save_path="CMA/CMA-OoDD/Images/perturb/pgd_visualization.png", amplification=10):
    """
    Visualize the original image, perturbed image and amplified absolute difference.

    Args:
        original_images: Original CLIP-normalized images (B, C, H, W).
        perturbed_images: Perturbed CLIP-normalized images (B, C, H, W).
        save_path: Path to save the visualization.
        amplification: Factor used to amplify the pixel differences.
    """

    device = original_images.device
    mean, std = get_clip_normalization(device)

    # Convert CLIP normalized images back to raw pixel space
    original_raw = clip_to_raw(original_images, mean, std)
    perturbed_raw = clip_to_raw(perturbed_images, mean, std)

    # Select the first image from the batch
    original = original_raw[0].detach().cpu().permute(1, 2, 0).numpy()
    perturbed = perturbed_raw[0].detach().cpu().permute(1, 2, 0).numpy()

    # Absolute pixel difference
    difference = abs(perturbed - original)

    # Amplify the difference for better visibility
    difference_visual = np.clip(difference * amplification, 0, 1)

    # Plot
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    axes[0].imshow(original)
    axes[0].set_title(f"Original\nPrediction: {og_pred}")

    axes[1].imshow(perturbed)
    axes[1].set_title(f"PGD Perturbed\nPrediction: {per_pred}")

    axes[2].imshow(difference_visual)
    axes[2].set_title(f"Absolute Difference (x{amplification})")

    for ax in axes:
        ax.axis("off")

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")

    print(f"Perturbation visualization saved to: {save_path}")

# def visualize_corruption(original_images, corrupted_images, corruption_type, og_pred, per_pred, severity=5, amplification=10, save_path="CMA/CMA-OoDD/Images/corruption/corruption_visualization.png"):

#     device = original_images.device
#     mean, std = get_clip_normalization(device)

#     # Convert CLIP normalized images back to raw pixel space
#     original_raw = clip_to_raw(original_images, mean, std)
#     corrupted_raw = clip_to_raw(corrupted_images, mean, std)

#     # Select the first image from the batch
#     original = original_raw[0].detach().cpu().permute(1, 2, 0).numpy()
#     corrupted = corrupted_raw[0].detach().cpu().permute(1, 2, 0).numpy()

#     # Absolute pixel difference
#     difference = np.abs(corrupted - original)

#     # Amplify the difference for better visibility
#     difference_visual = np.clip(difference * amplification, 0, 1)

#     # Plot
#     fig, axes = plt.subplots(1, 3, figsize=(15, 5))

#     axes[0].imshow(original)
#     axes[0].set_title(f"Original\nPrediction: {og_pred}")

#     axes[1].imshow(corrupted)
#     axes[1].set_title(f"{corruption_type.capitalize()} (Severity: {severity})\nPrediction: {per_pred}")

#     axes[2].imshow(difference_visual)
#     axes[2].set_title(f"Absolute Difference (x{amplification})")

#     for ax in axes:
#         ax.axis("off")

    # plt.tight_layout()
    # plt.savefig(save_path, dpi=300, bbox_inches="tight")

    # print(f"Corruption visualization saved to: {save_path}")

# def visualize_all_corruptions(original_images, corrupted_images_dict, severity=5, save_path="CMA/CMA-OoDD/Images/corruption/corruption_visualization.png"):

#     device = original_images.device
#     mean, std = get_clip_normalization(device)

#     # Convert original image back to raw pixel space
#     original_raw = clip_to_raw(original_images, mean, std)

#     # Select the first image from the batch
#     original = original_raw[0].detach().cpu().permute(1, 2, 0).numpy()

#     # Create a figure with 5 images in one row
#     fig, axes = plt.subplots(1, 5, figsize=(22, 5))

#     axes[0].imshow(original)
#     axes[0].set_title("Original")

#     corruption_types = ["noise", "blur", "patch", "blackwhite"]

#     for i, corruption_type in enumerate(corruption_types, start=1):

#         corrupted_raw = clip_to_raw(
#             corrupted_images_dict[corruption_type], mean, std
#         )

#         corrupted = corrupted_raw[0].detach().cpu().permute(1, 2, 0).numpy()

#         axes[i].imshow(corrupted)
#         axes[i].set_title(f"{corruption_type.capitalize()} (Severity: {severity})")

#         if i == 4: # blackwhite
#             axes[i].set_title(f"{corruption_type.capitalize()}")
            

#     for ax in axes:
#         ax.axis("off")

#     plt.tight_layout()
#     plt.savefig(save_path, dpi=300, bbox_inches="tight")

#     print(f"Corruption visualization saved to: {save_path}")

# PGD Attack
def attack_pgd(device, model, images, text_features_norm, labels=None, eps=8/255, alpha=1/255, iters=10, is_id=True, random_start=False):
    """
    Performs a PGD attack on the input images to generate adversarial examples (in raw pixel space [0 - 1]).

    ID: maximize Cross-Entropy loss with respect to the correct class.
    OOD: maximize the LogSumExp loss of ID logits, which encourages the model to be less confident about ID classes (untargeted attack).

    Args:
        device: The device to perform computations on (e.g., 'cuda' or 'cpu').
        model: The model to attack.
        images: The input images to perturb.
        text_features_norm: Normalized text features for computing logits.
        labels: Optional labels for targeted attacks.
        eps: Maximum perturbation allowed (in pixel space).
        alpha: Step size for each iteration of the attack.
        iters: Number of iterations for the attack.
        is_id: Whether to perform attack on ID or OOD classes.
        random_start: Whether to start from a random point within the epsilon ball.
    
    Returns:
        adv_images: The generated adversarial images.
    """

    mean, std = get_clip_normalization(device)

    was_training = model.training
    model.eval()  # Set model to evaluation mode

    original_raw = clip_to_raw(images, mean, std).detach()  # Convert to raw pixel space and detach from computation graph

    if random_start:
        # Start from a random point within the epsilon ball
        delta = torch.empty_like(original_raw).uniform_(-eps, eps)
        adv_raw = torch.clamp(original_raw + delta, 0.0, 1.0).detach()
    else:
        adv_raw = original_raw.clone().detach()

    text_features_norm = text_features_norm.to(device=device, dtype=torch.float16)

    # DataParallel handling
    clip_model = model.module if hasattr(model, "module") else model

    for _ in range(iters):

        # New leaf tensor for each iteration to ensure gradients are computed correctly
        adv_raw = adv_raw.detach()
        adv_raw.requires_grad = True

        with torch.enable_grad():
            # Raw [0, 1] -> CLIP normalized
            adv_norm = raw_to_clip(adv_raw, mean, std)

            # Forward pass
            image_features = clip_model.encode_image(adv_norm.to(device)).half()
            image_features = image_features / image_features.norm(dim=-1, keepdim=True)

            # ID class logits
            logits = image_features @ text_features_norm.T

            # Attack objective
            if is_id:
                if labels is not None:
                    # Maximize Cross-Entropy loss for ID attack
                    loss = F.cross_entropy(logits, labels)
                else:
                    raise ValueError("Labels must be provided for an ID attacks.")
            else:
                # Maximize LogSumExp loss for OOD attack - Failed kinda
                # loss = logits.logsumexp(dim=1).mean()

                # MaxLogit attack: maximize the highest logit (most confident ID class) to confuse the model into predicting ID classes for OOD samples
                # loss = logits.max(dim=1).values.mean()

                # MaxSoftmax attack: maximize the scaled softmax probability of the most confident ID class
                loss = F.softmax(logits / 0.01, dim=1).max(dim=1).values.mean()

            # Gradient only with respect to the input images
            grad = torch.autograd.grad(loss, adv_raw, only_inputs=True)[0]

        # Gradient ascent
        with torch.no_grad():
            adv_raw = adv_raw + alpha * grad.sign()
            # Project back to the epsilon ball and clip to [0, 1]
            delta = torch.clamp(adv_raw - original_raw, min=-eps, max=eps)
            adv_raw = torch.clamp(original_raw + delta, min=0.0, max=1.0)

    # Convert back to CLIP normalized space

    adv_images = raw_to_clip(adv_raw, mean, std).detach()

    if was_training:
        model.train()  # Restore original training state

    # print(f"Adv completed. Shape of adv_images: {adv_images.shape}, dtype: {adv_images.dtype}, device: {adv_images.device}")
    return adv_images # torch.Size([32, 3, 224, 224]), float32


def compute_adversarial_features(args, device, dataloader, model, text_features_norm, attack_type="none", is_id=True):
    """
    Computes adversarial (after FGSM/PGD)features for a given dataloader using the specified attack type.
    
    Returns the adversarial L2 normalized image features and the corresponding labels.

    """

    encoded_images = []
    all_labels = []
    visualization_done = False

    for images, labels in tqdm(dataloader):
        images = images.to(device)
        labels = labels.to(device)

        # Attack the images based on the specified attack type

        # PGD Attack
        if attack_type == "pgd":
            adv_images = attack_pgd(device, model, images, text_features_norm, labels=labels if is_id else None, eps=args.eps, alpha=args.alpha, iters=args.iters, is_id=is_id, random_start=args.random_start)

        # FGSM
        elif attack_type == "fgsm":
            adv_images = attack_pgd(device, model, images, text_features_norm, labels=labels if is_id else None, eps=args.eps, alpha=args.eps, iters=1, is_id=is_id, random_start=args.random_start)
        else:
            adv_images = images  # No attack

        # Visualization
        # if batch_idx == 28 and not visualization_done:

        #     with torch.no_grad():
        #         # Original image prediction
        #         original_embeddings = model.module.encode_image(images).half()
        #         original_embeddings = F.normalize(original_embeddings, dim=1)

        #         original_logits = original_embeddings @ text_features_norm.T
        #         original_pred = original_logits.argmax(dim=1)[0].item()

        #         # Perturbed image prediction
        #         perturbed_embeddings = model.module.encode_image(adv_images).half()
        #         perturbed_embeddings = F.normalize(perturbed_embeddings, dim=1)

        #         perturbed_logits = perturbed_embeddings @ text_features_norm.T
        #         perturbed_pred = perturbed_logits.argmax(dim=1)[0].item()

        #     # Class names from ImageFolder
        #     class_names, _ = Prompt_classes("imagenet")

        #     original_prediction = class_names[original_pred]
        #     perturbed_prediction = class_names[perturbed_pred]

        #     visualize_perturbation(images, adv_images, original_prediction, perturbed_prediction, amplification=10)
        #     visualization_done = True

        with torch.no_grad():
            embeddings = model.module.encode_image(adv_images).half().cpu()
            encoded_images.append(embeddings)
            all_labels.append(labels.cpu())

    features = torch.cat(encoded_images, dim=0)
    final_labels = torch.cat(all_labels, dim=0)

    # L2 normalization of the features
    features_norm = features / features.norm(dim=-1, keepdim=True)

    return features_norm, final_labels

def apply_corruption(device, images, corruption_type, severity=5):
    
    if corruption_type=="none" or severity==0:
        return images

    mean, std = get_clip_normalization(device)

    # CLIP normalized -> raw pixel space [0, 1]
    original_raw = clip_to_raw(images, mean, std).detach()

    corrupted = original_raw.clone()

    if corruption_type=="noise":

        noise = torch.randn_like(original_raw) * (severity * 0.08) * std 
        corrupted = original_raw + noise
        corrupted = torch.clamp(corrupted, 0.0, 1.0)  # Ensure pixel values are in [0, 1]
    
    elif corruption_type=="blur":

        k = (severity * 4) + 1

        blurrer = transforms.GaussianBlur(kernel_size=k, sigma=severity)

        corrupted = blurrer(original_raw)
        corrupted = torch.clamp(corrupted, 0.0, 1.0)
    
    elif corruption_type=="blackwhite":

        bw = transforms.Grayscale(num_output_channels=3)

        corrupted = bw(original_raw)
    
    elif corruption_type=="patch":

        _, _, h, w = original_raw.shape

        patch_size = min(severity * 20, h, w)
        
        x = torch.randint(0, w - patch_size + 1, (1,)).item()
        y = torch.randint(0, h - patch_size + 1, (1,)).item()

        corrupted[:, :, y:y+patch_size, x:x+patch_size] = 0.5

    # Convert back to CLIP normalized space
    corrupted_clip = raw_to_clip(corrupted, mean, std).detach()

    # if batch_idx == 28:

    #     with torch.no_grad():
    #         # Original image prediction
    #         original_embeddings = model.module.encode_image(images).half()
    #         original_embeddings = F.normalize(original_embeddings, dim=1)

    #         original_logits = original_embeddings @ text_features_norm.T
    #         original_pred = original_logits.argmax(dim=1)[0].item()

    #         # Perturbed image prediction
    #         perturbed_embeddings = model.module.encode_image(corrupted_clip).half()
    #         perturbed_embeddings = F.normalize(perturbed_embeddings, dim=1)

    #         perturbed_logits = perturbed_embeddings @ text_features_norm.T
    #         perturbed_pred = perturbed_logits.argmax(dim=1)[0].item()

    #     # Class names from ImageFolder
    #     class_names, _ = Prompt_classes("imagenet")

    #     original_prediction = class_names[original_pred]
    #     perturbed_prediction = class_names[perturbed_pred]                        

    #     visualize_corruption(
    #         images,
    #         corrupted_clip,
    #         corruption_type,
    #         original_prediction,
    #         perturbed_prediction,
    #         severity=severity,
    #         amplification=5
    #     )

    return corrupted_clip

