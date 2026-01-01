import torch
import os
import torch.nn.functional as F
from torchvision import transforms
from torchvision.utils import make_grid, save_image
from PIL import Image
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader
from torchvision import utils as vutils
from tqdm import tqdm
from ..config.train import training_config
from ..data.loader import get_loader
from ..model.vae import VAE, ColorAwareLoss
from ..test.test_vae import load_images_from_folder, test_and_save_vae_samples

# --- Training loop ---
def vae_train(
    vae,
    dataloader,
    epochs=30,
    lr=1e-3,
    beta=0.001,         # KL loss weight
    device='cuda',
    sample_interval=5 # Save/sample output every N epochs
):
    vae = vae.to(device)
    optim = torch.optim.AdamW(vae.parameters(), lr=lr)
    scheduler = CosineAnnealingLR(optimizer=optim, T_max=epochs, eta_min=1e-6)
    loss_fn = ColorAwareLoss(device=training_config.device)
    step = 0

    # Preload test images if provided
    test_images_folder = "figure/sample_test"
    if test_images_folder is not None:
        test_images = load_images_from_folder(test_images_folder, max_images=8, image_size=training_config.image_size, device=device)
    else:
        test_images = None

    for epoch in range(epochs):
        vae.train()
        total_loss = 0
        total_recon = 0
        total_kl = 0
        for batch in dataloader:
            imgs = batch['images'].to(device)
            optim.zero_grad()

            outputs, mu, logvar = vae(imgs)

            # reconstruction loss (output range [-1,1])
            recon_loss = F.l1_loss(outputs, imgs)
            # KL loss
            kl_loss = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())
            # Total loss
            loss = recon_loss + beta * kl_loss
            loss.backward()
            optim.step()

            total_loss += loss.item()
            total_recon += recon_loss.item()
            total_kl += kl_loss.item()
            step += 1

        scheduler.step()
        print(f"EPOCH {epoch+1}: Total loss: {total_loss/len(dataloader):.4f} | Recon: {total_recon/len(dataloader):.4f} | KL: {total_kl/len(dataloader):.4f}")

        # Sample/visualize
        if (epoch+1) % sample_interval == 0 or (epoch+1) == epochs:
            grid_img_path = os.path.join("figures/", f"output/vae_recon_epoch{epoch+1:03d}.png")
            test_and_save_vae_samples(vae, test_images, grid_img_path, device)

    # Save model weights
    torch.save(vae.state_dict(), 'vae_trained.pth')

if __name__ == "__main__":
    vae = VAE(in_channels=training_config.image_channels, latent_channels=training_config.latent_channels)
    # Count parameters
    total_params = sum(p.numel() for p in vae.parameters())
    trainable_params = sum(p.numel() for p in vae.parameters() if p.requires_grad)
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    dataloader = get_loader(training_config)
    vae_train(vae, dataloader, epochs=1000, device=training_config.device, sample_interval=10)