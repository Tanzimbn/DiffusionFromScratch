import torch
import os
import mlflow
import mlflow.pytorch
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

mlflow.set_tracking_uri("http://127.0.0.1:5000")
# mlflow.set_tracking_uri("http://localhost:5005/")
mlflow.set_experiment("Tanzim-VAE")
# --- Training loop ---
def vae_train(
    vae,
    dataloader,
    epochs=30,
    lr=1e-3,
    beta=0.1,         # KL loss weight
    device='cuda',
    sample_interval=5 # Save/sample output every N epochs
):
    vae = vae.to(device)
    optim = torch.optim.AdamW(vae.parameters(), lr=lr)
    scheduler = CosineAnnealingLR(optimizer=optim, T_max=epochs, eta_min=1e-6)
    loss_fn = ColorAwareLoss(device=training_config.device)
    step = 0

    # Load from last checkpoint if available
    start_epoch = 0
    latest_checkpoint = "mlflow_artifacts/vae_checkpoint_epoch_200.pth"
    if os.path.exists(latest_checkpoint):
        print(f"Loading full checkpoint from {latest_checkpoint}")
        checkpoint = torch.load(latest_checkpoint, map_location=device)
        vae.load_state_dict(checkpoint['model_state_dict'])
        optim.load_state_dict(checkpoint['optimizer_state_dict'])
        scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        start_epoch = checkpoint['epoch'] + 1
    else:
        start_epoch = 0

    os.makedirs("mlflow_artifacts", exist_ok=True)
    # Preload test images if provided
    test_images_folder = "figure/sample_test"
    if test_images_folder is not None:
        test_images = load_images_from_folder(test_images_folder, max_images=8, image_size=training_config.image_size, device=device)
    else:
        test_images = None

    for epoch in range(start_epoch, epochs):
        vae.train()
        total_loss = 0
        total_losses = {key: 0.0 for key in ['total_loss', 'pixel_loss', 'perceptual_loss', 'color_loss', 'detail_loss', 'kl_loss']}
        total_recon = 0
        total_kl = 0
        for batch in dataloader:
            imgs = batch['images'].to(device)
            optim.zero_grad()

            outputs, mu, logvar = vae(imgs)

            # reconstruction loss (output range [-1,1])
            # recon_loss = F.mse_loss(outputs, imgs)
            # # KL loss
            # kl_loss = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())
            # Total loss
            losses = loss_fn(outputs, imgs, mu, logvar, epoch)
            losses['total_loss'].backward()
            # loss = recon_loss + beta * kl_loss
            # loss.backward()
            optim.step()

            # total_loss += loss.item()
            # total_recon += recon_loss.item()
            # total_kl += kl_loss.item()
            for key in total_losses:
                total_losses[key] += losses[key]
            step += 1

        scheduler.step()
        mlflow.log_metric("learning_rate", scheduler.get_last_lr()[0], step=epoch)
        # print(f"EPOCH {epoch+1}: Total loss: {total_loss/len(dataloader):.4f} | Recon: {total_recon/len(dataloader):.4f} | KL: {total_kl/len(dataloader):.4f}")
        if epoch % 1 == 0:
            avg_losses = {k: v / len(dataloader) for k, v in total_losses.items()}
            mlflow.log_metrics({
                f"train_{k}": v for k, v in avg_losses.items()
            }, step=epoch)
            print(f'Epoch {epoch} '
                  f'Total: {avg_losses["total_loss"].item():.4f} '
                  f'Pixel: {avg_losses["pixel_loss"].item():.4f} '
                  f'Perceptual: {avg_losses["perceptual_loss"].item():.4f} '
                  f'Color: {avg_losses["color_loss"].item():.4f} '
                  f'Color: {avg_losses["kl_loss"].item():.4f} '
                  f'Beta: {losses["beta"]:.3f}')

        # Sample/visualize
        if (epoch+1) % 10 == 0 or (epoch+1) == epochs:
            grid_img_path = os.path.join("figures/", f"output1/vae_recon_epoch{epoch+1:03d}.png")
            pil_image = test_and_save_vae_samples(vae, test_images, grid_img_path, device, True)
            mlflow.log_image(
                                pil_image, 
                                f"reconstructions/epoch_{epoch+1:03d}_reconstruction.png"
                            )

        if (epoch + 1) % 100 == 0:
            checkpoint_path = f"mlflow_artifacts/vae_checkpoint_epoch_{epoch+1:03d}.pth"
            torch.save({
                    'epoch': epoch,
                    'model_state_dict': vae.state_dict(),
                    'optimizer_state_dict': optim.state_dict(),
                    'scheduler_state_dict': scheduler.state_dict(),
                    'losses': avg_losses,
            }, checkpoint_path)

    # Save model weights
    torch.save(vae.state_dict(), 'vae_trained.pth')
    mlflow.pytorch.log_model(vae, artifact_path="models/final_vae")
    print("Final model logged to MLflow.")

if __name__ == "__main__":
    vae = VAE(in_channels=training_config.image_channels, latent_channels=training_config.latent_channels)
    # Count parameters
    total_params = sum(p.numel() for p in vae.parameters())
    trainable_params = sum(p.numel() for p in vae.parameters() if p.requires_grad)
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    dataloader = get_loader(training_config)
    with mlflow.start_run():
        mlflow.log_params({
            "image_size": training_config.image_size,
            "image_channels": training_config.image_channels,
            "batch_size": training_config.train_batch_size,
            "learning_rate": 1e-3,
            "epochs": 2000,
        })

        mlflow.pytorch.autolog()
        vae_train(vae, dataloader, epochs=2000, device=training_config.device, sample_interval=10)