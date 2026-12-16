import torch
import torch.nn.functional as F

def build_projection_basis(text_features, rank=256):
    """
    Build the SVD-based projection basis from ID text embeddings.

    Args:
        text_features: L2-normalized text embeddings, shape [K, D] (K: number of texts/classes, D: embedding dimension). For example, (K=1000, D=512) for ImageNet
        rank: number of singular vectors to keep.

    Returns:
        basis: projection basis, shape [D, C] (C: number of components).
    """

    text_features = text_features.float()  # Ensure float32 for numerical stability

    # Z: [D, K]
    Z = text_features.T  # Transpose to get [D, K]

    # SVD: Z = U @ S @ V^T
    U, S, Vh = torch.linalg.svd(Z, full_matrices=False) # Don't compute full matrices for efficiency

    actual_rank = min(rank, U.shape[1])  # Ensure rank does not exceed available dimensions

    basis = U[:, :actual_rank].contiguous()  # [D, C], contiguous for memory efficiency

    # print(f"[COLA] Text embedding shape: {tuple(text_features.shape)}")
    # print(f"[COLA] SVD basis shape: {tuple(basis.shape)}")
    # print(f"[COLA] Requested rank: {rank}")
    print(f"[COLA] Actual rank: {actual_rank}")

    return basis

def project_features(features, basis, alpha=0.0, normalize=True):
    """
    Project image embeddings onto the text embedding subspace.

    x_filtered = P*x + alpha*(I-P)*x
    where P = basis @ basis^T (UU^T)

    Args:
        features: Image embeddings, shape [N, D] (N: number of images, D: embedding dimension).
        basis: SVD basis, shape [D, C] (C: number of components).
        alpha:
            0.0 -> Full projection onto the subspace (P*x)
            1.0 -> Original embedding (no filtering)
            0 < alpha < 1.0 -> Partial projection (P*x + alpha*(I-P)*x)
        normalize: L2 normalize the projected features (output embeddings).

    Returns:
        filtered_features: Projected image embeddings, shape [N, D].
    """

    original_dtype = features.dtype # features are on (GPU) device

    # Perform projection in float32
    x = features.float()  # [N, D], [50000, 512] for ImageNet, [9000, 512] for CIFAR-10
    U = basis.to(device=x.device, dtype=torch.float32)  # [D, C], [512, 256]

    # Projection: P*x = U @ U.T @ x
    # Equivalent row vector operation: P_x = x @ U @ U.T
    # [50000, 512] @ [512, 256] @ [256, 512] = [50000, 512], technically flattens the out-of-subspace components towards 0
    # while increasing the subspace componentsto be more dominant (i.e., the subspace components are amplified relative to the out-of-subspace components, thanks to normalization)
    projected = x @ U @ U.T  # [N, D], [50000, 512] for ImageNet, [9000, 512] for CIFAR-10

    # Preserve a controllable amount of the orthogonal component
    # (x - projected) for example: [-0.075, -0.002, 0.709] where negative values indicate the growth of the subspace components (after projection), positive values indicate the loss of the out-of-subspace components (after projection)
    # So the values of subspace components are not necessarily 0. 
    filtered = projected + alpha * (x - projected)  # [N, D]

    # Normalize for cosine similarity
    if normalize:
        filtered = F.normalize(filtered, p=2, dim=-1)

    return filtered.to(dtype=original_dtype)  # Return to original dtype

def get_residual_ratio(features, basis):
    """
    Calculate the relative magnitude of the component orthogonal to the text embedding subspace.

    Returns:
        residual_ratio: Tensor with shape [N].
    """

    x = features.float()  # [N, D]
    U = basis.to(device=x.device, dtype=torch.float32)  # [D, C]

    # Projection: P*x = U @ U.T @ x
    projected = x @ U @ U.T  # [N, D]

    # Residual: r = x - P*x
    residual = x - projected  # [N, D]

    ratio = (torch.norm(residual, p=2, dim=-1) / torch.norm(x, p=2, dim=-1).clamp(min=1e-8)) # [N]

    return ratio


def get_perturbation_subspace_ratios(clean_features, perturbed_features, basis):
    """
    Calculate the ratios of the !perturbation caused changes! in the text embedding subspace and the orthogonal subspace.
    For example, if the perturbation is mostly in the text embedding subspace, the ratio of the subspace component will be high, and the ratio of the orthogonal component will be low.
    This tells us how much the perturbation is aligned with the text embedding subspace.

    Args:
        clean_features: Original image embeddings, shape [N, D]. (N: number of images, D: embedding dimension).
        perturbed_features: Perturbed image embeddings, shape [N, D]. (both are [50000, 512] for ImageNet)
        basis: SVD basis, shape [D, C]. (i.e., [512, 256] for Rank256)
    """

    clean = clean_features.float()
    adv = perturbed_features.float()

    U = basis.to(device=clean.device, dtype=torch.float32)

    delta = adv - clean

    delta_parallel = (delta @ U) @ U.T  # [N, D]

    delta_perpendicular = delta - delta_parallel  # [N, D]

    total_norm = torch.norm(delta, p=2, dim=-1).clamp(min=1e-12)
    parallel_norm = torch.norm(delta_parallel, p=2, dim=-1) # IN vector length / norm
    perpendicular_norm = torch.norm(delta_perpendicular, p=2, dim=-1) # OUT vector length / norm

    # Ratios
    parallel_ratio = parallel_norm / total_norm
    perpendicular_ratio = perpendicular_norm / total_norm

    return parallel_ratio, perpendicular_ratio, parallel_norm, perpendicular_norm, total_norm


def print_cola_info(clean_features, perturbed_features, basis):
    """
    Print the clean and adversarial subspace ratios for analysis.
    """

    parallel_ratio, perpendicular_ratio, parallel_norm, perpendicular_norm, total_norm = get_perturbation_subspace_ratios(clean_features, perturbed_features, basis)

    in_energy = parallel_ratio.pow(2) # How much % of the adv delta feature is IN the top Rank_n
    out_energy = perpendicular_ratio.pow(2) # How much % of the adv delta feature is OUT of the top Rank_n

    print("Perturbation Subspace Analysis:")
    print(f"IN: Parallel ratio mean: {parallel_ratio.mean().item():.6f}")
    print(f"IN: Parallel energy: {in_energy.mean().item():.6f}")
    # print(f"Parallel std: {parallel_ratio.std().item():.6f}")
    print(f"OUT: Perpendicular ratio mean: {perpendicular_ratio.mean().item():.6f}")
    print(f"OUT: Perpendicular energy : {out_energy.mean().item():.6f}")
    # print(f"Perpendicular std: {perpendicular_ratio.std().item():.6f}")

    print("Norms:")
    # print(f"Parallel norm: {parallel_norm.mean().item():.6f}")
    # print(f"Perp norm: {perpendicular_norm.mean().item():.6f}")
    print(f"Total norm: {total_norm.mean().item():.6f}")
    print()



