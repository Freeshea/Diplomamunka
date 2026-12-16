import torch
import torch.nn.functional as F
from tqdm import tqdm
import numpy as np

from torchvision.transforms import functional as TF
from torchvision.transforms import InterpolationMode

from utils.perturbations import apply_corruption, attack_pgd
from utils.atac_plot import vis_th

def calc_analysis(consistency):
    thresholds = np.arange(0.50, 1.001, 0.025)

    for thr in thresholds:
        correction_maskth = consistency > thr

        correction_ratio = (correction_maskth.float().mean().item())

        print(
            f"Threshold: {thr:.3f} | "
            f"Corrected: {correction_ratio:.4f} | "
            f"{correction_maskth.sum().item()}/{len(consistency)}"
        )

def _unwrap_model(model):
    """
    Unwraps a model from DataParallel or DistributedDataParallel if it is wrapped.
    """
    return model.module if hasattr(model, "module") else model

def generate_atac_augmentations(images):
    """
    Generate five augmented versions of a batch of images.

    Args:
        images: Tensor of shape [B, C, H, W]

    Returns:
        Tensor of shape [5, B, C, H, W] (hflip + 4 rotates)
    """

    augmentations = []

    # Horizontal flip
    augmentations.append(TF.hflip(images)) # If img is a Tensor, it is expected to be in [..., H, W] format.

    # Rotations
    angles = [15, -15, 30, -30]

    for angle in angles:
        rotated = TF.rotate(images, angle=angle, interpolation=InterpolationMode.BILINEAR, expand=False, fill=0)

        augmentations.append(rotated)

    return torch.stack(augmentations, dim=0)

def extract_image_features(model, images):
    """
    Extract normalized image features from CLIP.

    Args:
        model: CLIP model
        images: Tensor of shape [B, C, H, W]

    Returns:
        Normalized image features of shape [B, D]
    """

    features = model.encode_image(images)
    features = F.normalize(features.float(), dim=1)

    return features

def calculate_drift(original_features, augmented_features):
    """
    Calculate drift vectors between the original and augmented features.

    Args:
        original_features: Tensor of shape [B, D]
        augmented_features: Tensor of shape [5, B, D]

    Returns:
        drift_vectors: Tensor of shape [5, B, D]
        mean_drift: Tensor of shape [B, D]
    """

    drift_vectors = (torch.unsqueeze(original_features, 0) - augmented_features)

    mean_drift = drift_vectors.mean(dim=0)

    # print(f"Drift vector shape: {drift_vectors.shape}")
    # print(f"Mean drift shape: {mean_drift.shape}")

    return drift_vectors, mean_drift

def calculate_consistency(drift_vectors, mean_drift):
    """
    Calculate the average cosine similarity between individual drift vectors and the mean drift vector.

    Args:
        drift_vectors: Tensor of shape [5, B, D]
        mean_drift: Tensor of shape [B, D]

    Returns:
        consistency: Tensor of shape [B,]
    """

    mean_drift_expanded = torch.unsqueeze(mean_drift, 0)

    cosine_similarities = F.cosine_similarity(drift_vectors, mean_drift_expanded, dim=2)

    consistency = cosine_similarities.mean(dim=0)

    return consistency

def apply_atac_correction(original_features, mean_drift, consistency, alpha=7, tau_threshold=0.85):
    """
    Apply ATAC feature correction based on drift consistency.

    Args:
        original_features: Tensor of shape [B, D]
        mean_drift: Tensor of shape [B, D]
        consistency: Tensor of shape [B,]
        alpha: Correction strength
        tau_threshold: Consistency threshold

    Returns:
        Corrected normalized features of shape [B, D]
    """

    correction_mask = consistency > tau_threshold

    # original_features + alpha * mean_drift - Wrong formula, good with -
    corrected_features = (original_features - alpha * mean_drift)

    features = torch.where(
        torch.unsqueeze(correction_mask, 1),
        corrected_features,
        original_features
    )

    features = F.normalize(features, dim=1)

    return features, correction_mask

def evaluate_alpha_sweep(original_features,mean_drift,consistency,labels,text_features_norm,tau_threshold=0.85,alphas=None):
    """
    Evaluate ID classification accuracy for different
    ATAC alpha values using cached features.

    Assumes:
        - ID labels are class indices
        - text_features_norm contains normalized ID text embeddings
        - higher cosine similarity corresponds to the predicted class
    """

    if alphas is None:
        alphas = [0, 0.5, 1, 2, 3, 5, 7, 10, 15, 20]

    original_features = original_features.float()
    mean_drift = mean_drift.float()
    consistency = consistency.float()
    text_features_norm = text_features_norm.float()
    labels = labels.long()

    correction_mask = consistency > tau_threshold

    print("\n--- ATAC Alpha Sweep ---")
    print(f"Fixed tau threshold: {tau_threshold}")
    print(
        f"Correction ratio: "
        f"{correction_mask.float().mean().item():.4f}"
    )

    results = []

    for alpha in alphas:

        corrected_features = (
            original_features - alpha * mean_drift
        )

        features = torch.where(
            correction_mask.unsqueeze(1),
            corrected_features,
            original_features
        )

        features = F.normalize(features, dim=1)

        logits = features @ text_features_norm.T

        predictions = logits.argmax(dim=1)

        accuracy = (
            predictions == labels
        ).float().mean().item()

        results.append({
            "alpha": alpha,
            "accuracy": accuracy
        })

        print(
            f"Alpha: {alpha:>5} | "
            f"ID Accuracy: {accuracy:.6f}"
        )

    return results

def get_atac_image_features(args, device, model, dataloader, alpha=7, tau_threshold=0.85, name="Base", text_features_norm=None, is_id=True, is_attack=False):
    """
    Extract ATAC-corrected image features from a dataloader.

    Args:
        args: CMA arguments
        device: CUDA or CPU
        model: (finetuned, CMA) CLIP model
        dataloader: DataLoader for the dataset(s)
        alpha: ATAC correction strength
        name: Name of the dataset (for visualization)
        tau_threshold: ATAC consistency threshold
        text_features_norm: Normalized features of ID class texts [N, D]
        is_id: Whether the dataset is the ID dataset (ImageNet or CIFAR-10)
        is_attack: Whether the input images should be adversarial

    Returns:
        features_norm: Tensor of shape [N, D]
        labels: Tensor of shape [N,]
    """

    clip_model = _unwrap_model(model)
    clip_model.eval()

    features_list = []
    all_labels = []

    # Analysis
    mean_drift_list = []
    consistency_list = []

    # Cached data for diagnostics
    original_features_list = []

    for batch_idx, (images, labels) in enumerate(tqdm(dataloader)):

        images = images.to(device)
        labels = labels.to(device)

        if is_attack:
            images = attack_pgd(device, clip_model, images, text_features_norm, labels=labels if is_id else None, eps=args.eps, alpha=args.alpha, iters=args.iters, is_id=is_id, random_start=args.random_start)
            # images = apply_corruption(device, images, args.corruption, args.severity) # none noise blur patch blackwhite
            
        # if batch_idx == 28:
        #     corruption_types = ["noise", "blur", "patch", "blackwhite"]
        #     corrupted_images_dict = {}
        #     for corruption in corruption_types:
        #         corrupted_images_dict[corruption] = apply_corruption(
        #             device,
        #             model,
        #             text_features_norm,
        #             images,
        #             batch_idx=-1,
        #             corruption_type=corruption,
        #             severity=5
        #         )
                
        #     visualize_all_corruptions(
        #         images,
        #         corrupted_images_dict,
        #         severity=5
        #     )

        with torch.no_grad():

            # Original image features
            original_features = extract_image_features(clip_model, images)

            # Generate augmentations
            augmented_images = generate_atac_augmentations(images)

            # Extract features from augmented images
            augmented_features_list = []

            for augmented_batch in augmented_images:

                augmented_batch = augmented_batch.to(device)

                augmented_features = extract_image_features(clip_model, augmented_batch)

                augmented_features_list.append(augmented_features)

            augmented_features = torch.stack(augmented_features_list, dim=0)

            # Calculate drift vectors
            drift_vectors, mean_drift = calculate_drift(original_features, augmented_features)

            # Calculate drift consistency
            consistency = calculate_consistency(drift_vectors, mean_drift)

            # Apply ATAC correction
            corrected_features, correction_mask = apply_atac_correction(original_features, mean_drift, consistency, alpha=alpha, tau_threshold=tau_threshold)

            features_list.append(corrected_features.half().cpu()) # corrected_features is normalized
            all_labels.append(labels.cpu())

            mean_drift_list.append(mean_drift.float().cpu())
            consistency_list.append(consistency.float().cpu())

            original_features_list.append(original_features.float().cpu())


    features_norm = torch.cat(features_list, dim=0)
    final_labels = torch.cat(all_labels, dim=0)

    final_mean_drift = torch.cat(mean_drift_list, dim=0)
    final_cons = torch.cat(consistency_list, dim=0)

    # Threshold analysis
    # calc_analysis(final_cons)

    # Plot
    # vis_th(final_cons, name)

    # Alpha sweep for adversarial ID data
    # if is_attack and is_id and text_features_norm is not None:

    #     evaluate_alpha_sweep(
    #         original_features=final_original_features,
    #         mean_drift=final_mean_drift,
    #         consistency=final_cons,
    #         labels=final_labels,
    #         text_features_norm=text_features_norm.cpu(),
    #         tau_threshold=tau_threshold,
    #         alphas = [0, 0.5, 1, 2, 3, 5, 7, 10, 15, 20]
    #     )

    return features_norm, final_labels