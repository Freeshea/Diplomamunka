import clip

import torch
from torch import nn
from PIL import Image
from torchvision.transforms import (
    Compose,
    Resize,
    CenterCrop,
    ToTensor,
    Normalize,
    RandomResizedCrop,
)


def _convert_to_rgb(image):
    return image.convert("RGB")


def _transform(n_px: int, is_train: bool):
    normalize = Normalize(
        (0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)
    )
    if is_train:
        return Compose(
            [
                RandomResizedCrop(n_px, scale=(0.9, 1.0), interpolation=Image.BICUBIC),
                _convert_to_rgb,
                ToTensor(),
                normalize,
            ]
        )
    else:
        return Compose(
            [
                Resize(n_px, interpolation=Image.BICUBIC),
                CenterCrop(n_px),
                _convert_to_rgb,
                ToTensor(),
                normalize,
            ]
        )

def set_model_clip(args):

    res = 224 # alap
    if "RN50x4" in args.models:
        res = 288
    elif "RN50x16" in args.models:
        res = 384
    elif "RN50x64" in args.models:
        res = 448
    elif "ViT-L/14@336px" in args.models:
        res = 336
    
    print(f"Using resolution: {res} for model: {args.models}")

    preprocess = _transform(res, args.is_train)
    model = None
    classification_head = None

    if args.is_train:
        model, _ = clip.load(args.models, device="cpu")
        if args.ckpt == "./":
            pass
        elif args.multiprocessing_distributed:
            torch.cuda.set_device(args.rank)
            model = model.cuda(args.rank)
            model = nn.parallel.DistributedDataParallel(model, device_ids=[args.rank])
        else:
            model = nn.DataParallel(model)
            checkpoint = torch.load(f"{args.ckpt}")
            model.load_state_dict(checkpoint["model_state_dict"])

        return model, preprocess
    
    else:
        model, _ = clip.load(args.models, device="cpu")

        if args.ckpt not in ["./", "none", "NONE", ""]:
            print(f"Loading fine-tuned weights from: {args.ckpt}")
            model = nn.DataParallel(model)
            checkpoint = torch.load(f"{args.ckpt}", map_location="cpu")
            
            # Ellenőrizzük a formátumot
            if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
                # Ha szótárban van
                state_dict = checkpoint["model_state_dict"]
            else:
                # Ha közvetlenül a súlyok vannak benne
                state_dict = checkpoint
            
            first_key = next(iter(state_dict))

            # Van-e "module." a kulcs nevében
            if first_key.startswith('module.'):
                model.load_state_dict(state_dict)

            else:
                # Ha a fájlban nincs "module.", akkor a DataParallel alatti modellbe tölti be (model.module)
                print("No 'module.' prefix found in checkpoint, loading into underlying model...")
                model.module.load_state_dict(state_dict)

            print("Weights loaded successfully!")

        else:
            print(f"Using default CLIP (no ckpt loaded).")
            model = nn.DataParallel(model)

        return model, classification_head, preprocess