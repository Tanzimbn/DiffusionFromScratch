import argparse
import os
import torch
from torchvision import utils as vutils
from torchvision import transforms
import numpy as np
from PIL import Image
from torch.amp import autocast
from ..config.train import training_config
from ..data.loader import get_loader
from ..model.vae import VAE  # Add your custom model names here as needed
from ..model.Unet import UNet

def log_image_mlflow_temp(img_tensor, max_images=1, upscale_factor=1):
    # Unnormalize if necessary
    if img_tensor.min() < 0 or img_tensor.max() > 1:
        print("unnormalize")
        img_tensor = img_tensor * 0.5 + 0.5  # from [-1, 1] to [0, 1]

    img_tensor = img_tensor.clamp(0, 1)

    # Create grid
    grid = vutils.make_grid(img_tensor[:max_images], nrow=6, normalize=False)

    # Convert to numpy image
    ndarr = (grid.permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
    image = Image.fromarray(ndarr)
    filename = f"figures/test_output/vae_unet.png"
    image.save(filename)

@torch.no_grad()
def sample_ddpm(model, vae, config, shift, std, max_images):
    model.eval()
    T = config.time_steps
    # image_size would be 8 size smaller than our expected output
    img = torch.randn(
            (max_images, config.latent_channels, config.image_size // 8, config.image_size // 8),
            device=config.device,
            dtype=torch.float32  # keep float32 here, NOT float16!
        )

    std = std.to(img.device)
    shift = shift.to(img.device)
    # img = img * vae.config.latent_magnitude + vae.config.latent_shift

    for t in reversed(range(T)):
        time_tensor = torch.full((img.size(0),), t, dtype=torch.long, device=config.device)
        beta_t = config.betas[t]
        alpha_t = config.alphas[t]
        alpha_cumprod_t = config.alphas_cumprod[t]

        with autocast(training_config.device, dtype=training_config.dtype):
            predicted_noise = model(img, time_tensor)

        # NaN check
        if torch.isnan(predicted_noise).any():
            print(f"NaN detected in predicted_noise at timestep {t}")
            break

        # Mean of posterior
        model_mean = (1 / torch.sqrt(alpha_t)) * (
            img - (beta_t / torch.sqrt(1 - alpha_cumprod_t + 1e-7)) * predicted_noise
        )

        if t > 0:
            noise = torch.randn_like(img)
            sigma = torch.sqrt(beta_t + 1e-7)
            img = model_mean + sigma * noise
        else:
            img = model_mean


    if vae is None:
        sampled = torch.clamp(img, -1.0, 1.0)  # Keep in valid range
    else:
        latent_unscaled = (img * (std + 1e-6) + shift) 
        print(f"Latent value after Unet: min = {latent_unscaled.min().item()}, max = {latent_unscaled.max().item()}")
        # latent_unscaled = latent_unscaled.clamp(-4.5, 4.5)
        decoded = vae.decode(latent_unscaled)  # extract tensor
        print(f"Latent value after vae decode: min = {decoded.min().item()}, max = {decoded.max().item()}")
        # sampled = (decoded - decoded.min()) / (decoded.max() - decoded.min() + 1e-8)
        sampled = (decoded + 1) / 2
        print(f"Latent value after vae decode and normalize: min = {sampled.min().item()}, max = {sampled.max().item()}")

    return sampled

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt_vae", type=str, required=True, help="Path to VAE checkpoint (.pth)")
    parser.add_argument("--ckpt_unet", type=str, required=True, help="Path to UNET checkpoint (.pth)")
    parser.add_argument("--out", type=str, default="figures/test_output/vae_recon_test.png", help="Where to save grid")
    parser.add_argument("--image_size", type=int, default=training_config.image_size)
    parser.add_argument("--latent_channels", type=int, default=training_config.latent_channels)
    parser.add_argument("--max_images", type=int, default=2)
    parser.add_argument("--gpu", default=training_config.device, help="Use CUDA device, e.g. 0")
    
    args = parser.parse_args()
    device = training_config.device

    # Dynamically import your VAE -- assumes your model class is in "vae_model.py"

    cls = eval("VAE")
    vae = cls(in_channels=training_config.image_channels, latent_channels=args.latent_channels)
    check_point = torch.load(args.ckpt_vae, map_location=training_config.device)
    vae.load_state_dict(check_point['model_state_dict'])
    vae.to(device)

    cls = eval("UNet")
    unet = cls(training_config.image_size, training_config.latent_channels)
    check_point = torch.load(args.ckpt_unet, map_location=training_config.device)
    unet.load_state_dict(check_point['model_state_dict'])
    unet.to(device)
    
    std = torch.tensor([[[[0.7647]],
                     [[0.7362]],
                     [[0.8301]],
                     [[2.3292]]]])

    shift = torch.tensor([[[[ 0.3675]],
                       [[-0.1458]],
                       [[-0.3212]],
                       [[ 0.6956]]]])

    img = sample_ddpm(unet, vae, training_config, shift, std, args.max_images)
    log_image_mlflow_temp(img, args.max_images)

if __name__ == "__main__":
    main()