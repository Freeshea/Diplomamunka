import torch
import torch.nn.functional as F
from tqdm import tqdm

import torchvision.transforms.functional as tvF


from utils.perturbations import apply_corruption, attack_pgd

def apply_tte_transform(images, transform, padding=4):
    """
    Apply a single TTE transformation to a batch of images.

    Args:
        images: Tensor [B, C, H, W]
        transform: Transformation name
        padding: Padding size for crop transform

    Returns:
        Transformed image batch [B, C, H, W]
    """

    if transform == "id": # identity
        return images
    
    elif transform == "hflip":
        return torch.flip(images, dims=[3])

    elif transform == "vflip":
        return torch.flip(images, dims=[2])

    elif transform == "rotate_90_counter":
        return torch.rot90(images, k=1, dims=[2, 3]) # Rotate 90 degrees counter-clockwise

    elif transform == "rotate_90_clock":
        return torch.rot90(images, k=-1, dims=[2, 3]) # Rotate 90 degrees clockwise

    elif transform == "rotate_15_counter":
        # Rotate 15 degrees counter-clockwise
        # Note: This requires interpolation and may introduce artifacts.
        return tvF.rotate(images, angle=15, fill=0) # fill=0 for padding

    elif transform == "rotate_15_clock":
        # Rotate 15 degrees clockwise
        return tvF.rotate(images, angle=-15, fill=0) # fill=0 for padding

    elif transform.startswith("crop_"):
        # Pad the image
        padded = F.pad(
            images,
            (padding, padding, padding, padding), # (left, right, top, bottom)
            mode="constant",
            value=0 # CLIP normalized, so 0 means the mean pixel value (not black)
        )

        _, _, height, width = images.shape

        crop_positions = {
            "crop_tl": (0, 0),                  # top-left
            "crop_tc": (0, padding),            # top-center
            "crop_tr": (0, 2 * padding),        # top-right
            "crop_bl": (2 * padding, 0),        # bottom-left
            "crop_bc": (2 * padding, padding),  # bottom-center
            "crop_br": (2 * padding, 2 * padding), # bottom-right
        }

        if transform not in crop_positions:
            raise ValueError(f"Unknown crop transformation: {transform}")

        top, left = crop_positions[transform]

        # Crop the padded image to original size
        # For example, for top-left crop: padded[:, :, 0:224, 0:224]
        return padded[:, :, top:top + height, left:left + width] # [B, C, 224, 224]

    else:
        raise ValueError(f"Unknown transformation: {transform}")


def get_tte_image_features(args, device, model, dataloader, transforms=None, padding=4, text_features_norm=None, is_id=False, is_attack=True):
    """
    Extract and average normalized CLIP image embeddings from the original and transformed images.

    Args:
        model: CLIP model
        dataloader: DataLoader for the images
        transforms: List of transformations
        padding: Padding size for crop transformations

    Returns:
        L2-normalized image embeddings [B, D]
    """

    if transforms is None:
        transforms = ["id"]

    encoded_images = []
    all_labels = []

    model.eval()

    for images, labels in tqdm(dataloader):

        images = images.to(device)
        labels = labels.to(device)

        transform_embeddings = []

        # PGD Attack 
        if is_attack:
            images = attack_pgd(device, model, images, text_features_norm, labels=labels if is_id else None, eps=args.eps, alpha=args.alpha, iters=args.iters, is_id=is_id, random_start=args.random_start)
            # images = apply_corruption(device, images, args.corruption, args.severity)
            
        with torch.no_grad():

            for transform in transforms:
                transformed_images = apply_tte_transform(images, transform, padding=padding)

                embeddings = model.module.encode_image(transformed_images)
                embeddings = F.normalize(embeddings.float(), dim=-1)

                transform_embeddings.append(embeddings)

                # Flipped crop embedding - Also don't need hflip because this flips the identity "transform" to produce hflip
                # Use: transforms = ["id","crop_tl","crop_tc","crop_tr","crop_bl","crop_bc","crop_br"]
                flipped_images = torch.flip(transformed_images, dims=[3]) # dims=[3], because of W flip: [B, C, H, W]

                flipped_embeddings = model.module.encode_image(flipped_images)
                flipped_embeddings = F.normalize(flipped_embeddings.float(),dim=-1)

                transform_embeddings.append(flipped_embeddings)

                del transformed_images
                # del flipped_images

            # Average embeddings from all transforms
            mean_embeddings = torch.stack(transform_embeddings, dim=0).mean(dim=0)

            mean_embeddings = F.normalize(mean_embeddings, dim=-1)

            encoded_images.append(mean_embeddings.half().cpu())
            all_labels.append(labels.cpu())

            del transform_embeddings
            del mean_embeddings

    features = torch.cat(encoded_images, dim=0)
    final_labels = torch.cat(all_labels, dim=0)

    return features, final_labels
