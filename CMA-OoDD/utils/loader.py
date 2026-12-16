import torch
import os
import clip
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms
from PIL import Image
import pandas as pd
from prompt import Prompt_classes


def get_imagenet_dataset(args, preprocess, mode='train'):
    if mode == 'val':
        path = f'{args.dir}/imagenet_1k/validation_data' # Mert nem /val a mappa neve
    else:
        path = f'{args.dir}/imagenet_1k/training_data'
    return datasets.ImageFolder(root=path, transform=preprocess)


def get_ood_dataset(args, preprocess, dataset_name):
    paths = {
        'iNaturalist': f'{args.dir}/MOS/iNaturalist', # .../data_dir/MOS/
        'SUN': f'{args.dir}/MOS/SUN',
        'Places': f'{args.dir}/MOS/Places',
        'dtd': f'{args.dir}/MOS/dtd/images'
    }
    return datasets.ImageFolder(root=paths[dataset_name], transform=preprocess)


# def get_clip_texts(args, imagenet_classes, device=None): # Useless
#     with torch.no_grad():
#         if args.prompt_name == 'The nice':
#             prompt = "The nice {}"
#         elif args.prompt_name == 'a photo of a':
#             prompt = "a photo of a {}"
#         else:
#             prompt = "{}"
#         texts_in = clip.tokenize([prompt.format(c) for c in imagenet_classes])
#         if device:
#             texts_in = texts_in.to(device)
#     return texts_in

# def train_loader(args, preprocess, device=None):
#     imagenet_classes, _ = Prompt_classes('imagenet')
#     imagenet_train = get_imagenet_dataset(args, preprocess, 'train')
#     in_dataloader = DataLoader(imagenet_train, shuffle=True, batch_size=args.bs, num_workers=4)

#     texts_in = get_clip_texts(args, imagenet_classes)
#     return in_dataloader, texts_in


def test_loader_MOS(args, preprocess, device):
    imagenet_test = get_imagenet_dataset(args, preprocess, 'val')
    datasets_names = ['iNaturalist', 'SUN', 'Places', 'dtd']

    in_dataloader = DataLoader(imagenet_test, shuffle=False, batch_size=args.bs, num_workers=4)
    out_dataloader = [DataLoader(get_ood_dataset(args, preprocess, name), shuffle=False, batch_size=args.bs, num_workers=4)
                      for name in datasets_names]

    return in_dataloader, out_dataloader


IMAGENET_PATH_CACHE = {}
class image_title_dataset(Dataset):
    def __init__(self, annotation='', transforms=None, args=None):
        self.transforms = transforms
        self.annotation = annotation
        self.args = args
        files = pd.read_csv(annotation, sep=' ', header=None)
        self.data = files[0]
        self.targets = files[1]

        if 'test_imagenet.txt' in annotation:
            self._build_imagenet_cache()

    def _build_imagenet_cache(self):
        global IMAGENET_PATH_CACHE

        if IMAGENET_PATH_CACHE:
            return
            
        print("Building ImageNet path index ...")

        val_root = os.path.join(self.args.dir, 'OpenOOD/images_largescale/imagenet_1k/validation_data')
        
        for root, dirs, files in os.walk(val_root):
            for f in files:
                if f.endswith('.JPEG') or f.endswith('.jpg'):
                    rel_path = os.path.relpath(os.path.join(root, f), val_root)
                    IMAGENET_PATH_CACHE[f] = rel_path
        print(f"Index built! Found {len(IMAGENET_PATH_CACHE)} images.")

    def __getitem__(self, idx):
        classic_datasets = ['cifar10', 'cifar100', 'mnist', 'svhn', 'tin', 'textures', 'places365']
        
        if any(d in self.annotation for d in classic_datasets):
            base_path = 'images_classic'
        else:
            base_path = 'images_largescale'        

        full_original_path = self.data[idx]
        filename = os.path.basename(full_original_path)
        
        if 'test_imagenet.txt' in self.annotation:

            if filename in IMAGENET_PATH_CACHE:
                sub_path = f"imagenet_1k/validation_data/{IMAGENET_PATH_CACHE[filename]}"
            else:
                sub_path = full_original_path.replace('val/', 'validation_data/')
        else:
            sub_path = full_original_path

        img_path = os.path.join(self.args.dir, 'OpenOOD', base_path, sub_path)        
        try:
            image = self.transforms(Image.open(img_path).convert('RGB'))
            return image, self.targets[idx]
        except Exception as e:
            print(f"Error loading image: {img_path}")
            raise e

    def __len__(self):
        return len(self.data)

def test_loader_OpenOOD(args, preprocess, device):
    dataset_names = [
        'test_imagenet.txt',   # ID - 45000 Image
        'test_ssb_hard.txt',
        'test_ninco.txt',
        'test_inaturalist.txt',
        'test_textures.txt',
        'test_openimage_o.txt'
    ]

    loaders = [DataLoader(image_title_dataset(f'{args.dir}/OpenOOD/benchmark_imglist/imagenet/{name}', preprocess, args),
                          shuffle=False, batch_size=args.bs, num_workers=4) for name in dataset_names]

    in_dataloader = loaders[0]
    out_dataloader = loaders[1:]

    return in_dataloader, out_dataloader


# CIFAR-10 loader
def test_loader_CIFAR10(args, preprocess, device):
    dataset_names = [
        'test_cifar10.txt',   # ID
        'test_cifar100.txt',  # Near-OOD 
        'test_tin.txt',       # Near-OOD Tiny ImageNet
        'test_mnist.txt',     # Far-OOD 
        'test_svhn.txt',      # Far-OOD 
        'test_texture.txt',   # Far-OOD 
        'test_places365.txt'  # Far-OOD 
    ]

    loaders = [DataLoader(image_title_dataset(f'{args.dir}/OpenOOD/benchmark_imglist/cifar10/{name}', preprocess, args),
                          shuffle=False, batch_size=args.bs, num_workers=4) for name in dataset_names]
    
    in_dataloader = loaders[0]
    out_dataloader = loaders[1:]

    return in_dataloader, out_dataloader

# def train_loader_CIFAR10(args, preprocess):
    # Az útvonal, amit megadtál
    cifar_train_path = args.dir
    
    if not os.path.exists(cifar_train_path):
        # Ha nincs 'train' almappa, próbáljuk meg a főmappát
        raise FileNotFoundError(f"Hiba: A megadott mappa nem létezik: {cifar_train_path}")

    print(f"Loading CIFAR-10 training data from: {cifar_train_path}")
    
    # ImageFolder használata
    train_dataset = datasets.ImageFolder(root=cifar_train_path, transform=preprocess)
    
    train_dataloader = DataLoader(
        train_dataset, 
        batch_size=args.bs, 
        shuffle=True, 
        num_workers=4,
        pin_memory=True # Gyorsítja az adatátvitelt GPU-ra
    )
    
    # Az osztálynevek lekérése a mappanevekből
    classes = train_dataset.classes
    
    # Promptok generálása
    if args.prompt_name == 'The nice':
        prompt = "The nice {}"
    elif args.prompt_name == 'a photo of a':
        prompt = "a photo of a {}"
    else:
        prompt = "{}"
    
    texts_in = clip.tokenize([prompt.format(c) for c in classes])
    
    return train_dataloader, texts_in