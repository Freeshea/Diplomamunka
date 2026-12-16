import os
import torch
import torch.nn.functional as F
from tqdm import tqdm
from torch.amp import autocast, GradScaler
from torch.optim.lr_scheduler import CosineAnnealingLR
import matplotlib.pyplot as plt

def pgd_attack(model, images, texts, labels, scale, eps=8/255, alpha=2/255, iters=10, visualize=False):
    """
    PGD-10 támadás a CMA loss maximalizálására.
    """
    model.eval()
    adv_images = images.clone().detach()

    vis_steps = []
    if visualize:
        vis_steps.append(denormalize(images[4]).cpu().permute(1, 2, 0).numpy())


   # Becsült normalizált határok (kb. -2.0 és 2.0 között)
    lower_bound = (torch.tensor([0,0,0]).to(images.device).view(3,1,1) - 0.48) / 0.26
    upper_bound = (torch.tensor([1,1,1]).to(images.device).view(3,1,1) - 0.48) / 0.26

    # Random kezdőpont az eps környezeten belül
    adv_images = adv_images + torch.empty_like(adv_images).uniform_(-eps, eps)
    adv_images = torch.clamp(adv_images, 0, 1)

    for i in range(iters):
        adv_images.requires_grad = True
        
        # Forward pass a jelenlegi perturbált képpel
        with torch.enable_grad():
            image_embeddings, text_embeddings, _ = model(adv_images, texts)
            image_embeddings = image_embeddings / image_embeddings.norm(dim=-1, keepdim=True)
            norm_text_embeddings = text_embeddings / text_embeddings.norm(dim=-1, keepdim=True)
            # Az átlót akarjuk csökkenteni
            sim = scale * (image_embeddings * norm_text_embeddings).sum(dim=-1)
            # Egyszerűsített loss a támadáshoz
            loss = -sim.mean()

        model.zero_grad()
        loss.backward()


        with torch.no_grad():
            grad = adv_images.grad.detach()
            adv_images = adv_images + alpha * grad.sign()
            # Visszavágás
            delta = torch.clamp(adv_images - images, min=-eps, max=eps)
            # adv_images = torch.clamp(images + delta, min=0, max=1)
            adv_images = images + delta

            if visualize and (i in [0, 2, 5, 9]):
                vis_steps.append(denormalize(adv_images[4]).cpu().permute(1, 2, 0).numpy())

    if visualize:
        # Ábra készítése
        fig, axs = plt.subplots(1, 5, figsize=(15, 5))
        titles = ['Original', 'Iter 1', 'Iter 3', 'Iter 6', 'Final (10)']
        for idx, (img, title) in enumerate(zip(vis_steps, titles)):
            axs[idx].imshow(img)
            axs[idx].set_title(title)
            axs[idx].axis('off')
        
        plt.savefig('/CMA/CMA-OoDD/Images/attack_debug.png')
        plt.close()
        print("Attack visualization saved to CMA/LOGS/attack_debug.png")

    model.train()
    return adv_images.detach()

def train(args, model, in_dataloader, in_texts, device):
    print(f"Adversarial Training starting with {args.methods} on {device}")

    in_texts = in_texts.to(device)

    scaler = GradScaler() # Mixed Precision a memóriaspóroláshoz
    loss_img = torch.nn.CrossEntropyLoss()
    loss_txt = torch.nn.CrossEntropyLoss()

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.1)

    # Gradient Accumulation beállítás
    accumulation_steps = 32

    # Kiszámoljuk az összes lépésszámot
    total_steps = (len(in_dataloader) * args.epochs) // accumulation_steps 
    

    scheduler = CosineAnnealingLR(optimizer, T_max=total_steps, eta_min=1e-7)

    for epoch in range(1, args.epochs + 1):
            model.train()
            pbar = tqdm(in_dataloader, desc=f"Epoch {epoch}")

            for i, (images, labels) in enumerate(pbar):
                images, labels = images.to(device), labels.to(device)
                texts = in_texts[labels]

                do_vis = (epoch == 1 and i == 0)

                # --- 1. TISZTA (CLEAN) FORWARD PASS ---
                with autocast(device_type='cuda'):
                    image_embeddings, text_embeddings, scale = model(images, texts)
                    
                    # Normalizálás
                    image_embeddings = image_embeddings / image_embeddings.norm(dim=-1, keepdim=True)
                    norm_text_embeddings = text_embeddings / text_embeddings.norm(dim=-1, keepdim=True)

                    # CMA Loss számítása tiszta képeken
                    logits_per_image = scale * image_embeddings @ norm_text_embeddings.T
                    logits_per_text = logits_per_image.T
                    ground_truth = torch.arange(images.shape[0], device=device)

                    clean_image_loss = loss_img(logits_per_image, ground_truth)
                    clean_text_loss = loss_txt(logits_per_text, ground_truth)
                    clean_t_loss_text = -torch.logsumexp(logits_per_text, dim=1).mean()
                    clean_t_loss_image = -torch.logsumexp(logits_per_image, dim=1).mean()

                    clean_loss = (clean_image_loss + clean_text_loss) / 2 + \
                                args.lam * (clean_t_loss_text + clean_t_loss_image) / 2

                # Gradiens felhalmozás a tiszta ágból
                scaler.scale(clean_loss / (2 * accumulation_steps)).backward()

                # --- 2. TÁMADÁS GENERÁLÁSA (PGD-10) ---
                # A skálázó tényezőt az előző forward pass-ból vesszük (gradiens nélkül)
                current_scale = scale.detach()
                adv_images = pgd_attack(model, images, texts, labels, current_scale, visualize=do_vis)

                # --- 3. TÁMADOTT (ADV) FORWARD PASS ---
                with autocast(device_type='cuda'):
                    adv_image_embeddings, adv_text_embeddings, scale = model(adv_images, texts)
                    
                    # Normalizálás
                    adv_image_embeddings = adv_image_embeddings / adv_image_embeddings.norm(dim=-1, keepdim=True)
                    adv_norm_text_embeddings = adv_text_embeddings / adv_text_embeddings.norm(dim=-1, keepdim=True)

                    # CMA Loss számítása támadott képeken
                    adv_logits_per_image = scale * adv_image_embeddings @ adv_norm_text_embeddings.T
                    adv_logits_per_text = adv_logits_per_image.T

                    adv_image_loss = loss_img(adv_logits_per_image, ground_truth)
                    adv_text_loss = loss_txt(adv_logits_per_text, ground_truth)
                    adv_t_loss_text = -torch.logsumexp(adv_logits_per_text, dim=1).mean()
                    adv_t_loss_image = -torch.logsumexp(adv_logits_per_image, dim=1).mean()

                    adv_loss = (adv_image_loss + adv_text_loss) / 2 + \
                            args.lam * (adv_t_loss_text + adv_t_loss_image) / 2

                # Gradiens felhalmozás a támadott ágból
                scaler.scale(adv_loss / (2 * accumulation_steps)).backward()

                # --- 4. OPTIMIZER LÉPÉS ---
                if (i + 1) % accumulation_steps == 0:
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad()
                    scheduler.step()

                # Logolás: a két loss átlaga
                current_total_loss = (clean_loss.item() + adv_loss.item()) / 2
                pbar.set_postfix({"loss": f"{current_total_loss:.4f}"})

            # Mentés minden epoch végén a megadott helyre
            save_path = f"/CMA/CMA-OoDD/Tmodels/CLEAN_advTrain_cifar_epoch_{epoch}.pt"
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            torch.save(model.state_dict(), save_path)
            print(f"Model saved to {save_path}")


def denormalize(tensor):
    mean = torch.tensor([0.48145466, 0.4578275, 0.40821073]).to(tensor.device).view(3,1,1)
    std = torch.tensor([0.26862954, 0.26130258, 0.27577711]).to(tensor.device).view(3,1,1)
    return torch.clamp(tensor * std + mean, 0, 1)