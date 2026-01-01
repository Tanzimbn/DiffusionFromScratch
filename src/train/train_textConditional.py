import mlflow
import mlflow.pytorch
import io
import os
import torch
import torchvision.utils as vutils
from torchvision.utils import make_grid, save_image
from pathlib import Path
import torch.nn.functional as F

import numpy as np
import matplotlib.pyplot as plt
from ..config.train import training_config
from ..data.loader import get_loader
from ..model.Unet import UNet, UnetTextCond
from ..model.NoiseScheduler import forward_diffusion_sample
from diffusers.optimization import get_cosine_schedule_with_warmup
from torch.amp import autocast
from ..model.vae import VAE
from ..data.clip import generate_text_context
from PIL import Image

mlflow.set_tracking_uri("http://127.0.0.1:5000")
mlflow.set_experiment("Tanzim-TextConditional1")

@torch.no_grad()
def sample_ddpm(model, vae, config, shift, std, captions):
    model.eval()
    T = config.time_steps
    # image_size would be 8 size smaller than our expected output
    img = torch.randn(
            (config.eval_batch_size, config.latent_channels, config.image_size // 8, config.image_size // 8),
            device=config.device,
            dtype=torch.float32  # keep float32 here, NOT float16!
        )

    std = std.to(img.device)
    shift = shift.to(img.device)

    text_context = generate_text_context(captions)

    for t in reversed(range(T)):
        time_tensor = torch.full((img.size(0),), t, dtype=torch.long, device=config.device)
        beta_t = config.betas[t]
        alpha_t = config.alphas[t]
        alpha_cumprod_t = config.alphas_cumprod[t]

        with autocast(training_config.device, dtype=training_config.dtype):
            predicted_noise = model(img, time_tensor, text_context)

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
        decoded = vae.decode(latent_unscaled)  # extract tensor
        print(f"Latent value after vae decode: min = {decoded.min().item()}, max = {decoded.max().item()}")
        sampled = (decoded + 1) / 2  # Normalize to [0,1]
        sampled = sampled.clamp(0, 1)                # clamp the tensor
        print(f"Latent value after vae decode and normalize: min = {sampled.min().item()}, max = {sampled.max().item()}")

    return sampled

def log_image_mlflow_temp(img_tensor, epoch_num=1, max_images=1, upscale_factor=1):
    """
    Logs a grid of generated 64x64 images to MLflow.
    - img_tensor: shape (B, C, 64, 64), values in [-1, 1] or [0, 1]
    - epoch_num: current epoch number
    """
    
    # Unnormalize if necessary
    if img_tensor.min() < 0 or img_tensor.max() > 1:
        print("unnormalize")
        img_tensor = img_tensor * 0.5 + 0.5  # from [-1, 1] to [0, 1]

    img_tensor = img_tensor.clamp(0, 1)

    # Create grid
    grid = vutils.make_grid(img_tensor[:max_images], nrow=4, normalize=False)

    # Convert to numpy image
    ndarr = (grid.permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
    image = Image.fromarray(ndarr)

    # Resize for better visibility (e.g., from 256x256 → 1024x1024)
    # upscaled = image.resize(
    #     (image.width * upscale_factor, image.height * upscale_factor),
    #     resample=Image.NEAREST  # keeps pixel sharpness
    # )

    # Save and log to MLflow
    filename = f"figures/textconditional/generated_image_epoch_{epoch_num:04d}.png"
    image.save(filename)
    mlflow.log_artifact(filename)


def get_loss(model, x_0, t, step, vae, texts):
    x_noisy, noise = forward_diffusion_sample(x_0, t, training_config.device)
    noise_pred = model(x_noisy, t, texts)
    # if step % 100 == 0:
    #     plot_diffusion_outputs(x_0, x_noisy, noise, noise_pred, vae, index=0)
    return F.l1_loss(noise_pred, noise)


def compute_grad_norms(model, module_names=None, weights_only=True):
    """
    Computes L2 norm of gradients for specified submodules of the model.

    Args:
        model (nn.Module): The full model.
        module_names (list[str]): List of submodule names to compute gradients for.
            E.g., ["down_sample1", "down_sample2", "up_sample1", "bottleNeck"]
        weights_only (bool): If True, only consider weight parameters.

    Returns:
        dict: A dictionary mapping module names to gradient norms.
    """
    if module_names is None:
        module_names = ["down_sample1", "down_sample2", "down_sample3", "up_sample3", "up_sample1", "up_sample2", "bottleNeck"]

    grad_norms = {}

    for name in module_names:
        module = getattr(model, name, None)
        if module is None:
            continue

        total_norm_sq = 0.0
        for param_name, param in module.named_parameters():
            if param.grad is None:
                continue
            if weights_only and "weight" not in param_name:
                continue
            total_norm_sq += param.grad.detach().data.norm(2).item() ** 2

        grad_norms[name] = total_norm_sq ** 0.5

    return grad_norms


def log_grad_norms(model, step=0):
    grad_norm_bias = compute_grad_norms(model)

    # Log each gradient norm as a metric
    mlflow.log_metrics({
        "grad_norm__wight_down_1": grad_norm_bias["down_sample1"],
        "grad_norm__wight_down_2": grad_norm_bias["down_sample2"],
        "grad_norm_weight_down_3": grad_norm_bias["down_sample3"],
        "grad_norm_weight_up_1": grad_norm_bias["up_sample1"],
        "grad_norm_weight_up_2": grad_norm_bias["up_sample2"],
        "grad_norm_weight_up_3": grad_norm_bias["up_sample3"],
        "grad_norm_weight_bottleneck": grad_norm_bias["bottleNeck"]
    }, step=step)


def save_checkpoint(model, optimizer, epoch, base_dir="checkpoints/new"):
    filename = f"checkpoint_epoch_{epoch}.pth"
    local_path = os.path.join(base_dir, filename)

    os.makedirs(base_dir, exist_ok=True)

    checkpoint = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict()
    }

    torch.save(checkpoint, local_path)
    # mlflow.log_artifact(local_path, artifact_path=base_dir)

def load_checkpoint(model, optimizer, checkpoint_path):
    checkpoint = torch.load(checkpoint_path, map_location=training_config.device)  # or your device

    model.load_state_dict(checkpoint["model_state_dict"])
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

    start_epoch = checkpoint["epoch"] + 1  # Resume from next epoch

    return model, optimizer, start_epoch


def get_vae_latent(vae, img):
    vae.eval()
    with torch.no_grad():
        mu, logvar = vae.encode(img)
        latent = mu
    return latent

def trainUNet():

    #  vae part
    vae = VAE(in_channels=training_config.image_channels, latent_channels=training_config.latent_channels).to(training_config.device)
    check_point = torch.load('mlflow_artifacts/vae_checkpoint_epoch_1700.pth', map_location=training_config.device)
    vae.load_state_dict(check_point['model_state_dict'])
    vae.eval()
    for param in vae.parameters():
        param.requires_grad = False
    train_dataloader = get_loader(training_config, True, "src/data/captions.json", vae)

    print("Encoding Done!")
    model = UnetTextCond(training_config.image_size, training_config.latent_channels, 64).to(training_config.device)
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    mlflow.log_metric("unet_total_params", total_params)
    
    optimizer = torch.optim.AdamW(model.parameters(), lr=training_config.learning_rate)
    lr_scheduler = get_cosine_schedule_with_warmup(
        optimizer=optimizer,
        num_warmup_steps=training_config.lr_warmup_steps,
        num_training_steps=(len(train_dataloader) * training_config.num_epochs),
    )

    start_epoch = 0
    # Load from checkpoint
    # checkpoint_path = "checkpoints/new/checkpoint_epoch_2999.pth"
    # model, optimizer, start_epoch = load_checkpoint(model, optimizer, checkpoint_path)


    # need if reload a checkpoint and reset learning rate
    # for param_group in optimizer.param_groups:
    #     param_group['lr'] = training_config.learning_rate

    for epoch in range(start_epoch, training_config.num_epochs):
        epoch_loss = 0.0
        
        for step, batch in enumerate(train_dataloader):
            latents = batch["images"].to(training_config.device)  # (B, C, H/8, W/8)
            texts = batch["texts"]

            # print(texts.shape)
            
            optimizer.zero_grad()

            latent_images = latents.to(training_config.device).to(training_config.dtype)
            batch_size = latent_images.shape[0]

            global_step = epoch * len(train_dataloader) + step
            t = torch.randint(0, training_config.time_steps, (batch_size, ), device=training_config.device)
            with autocast(training_config.device, dtype=training_config.dtype):
                loss = get_loss(model, latent_images, t, global_step, vae, texts)
            mlflow.log_metric("train_loss", loss.item(), step=global_step)

            loss.backward()

            # scaler.unscale_(optimizer)
            if global_step % 100 == 0:
                log_grad_norms(model, global_step)
                

            # scaler.step(optimizer)
            optimizer.step()
            # scaler.update()
            epoch_loss += loss.item()

            # if (epoch + 1) % 10 == 0 and step == 0:
                # print(f"Epoch {epoch} | step {step:03d} Loss: {loss.item()} ")
        
        if (epoch + 1) % 10 == 0:
            print("image coming")
            generated = sample_ddpm(model, vae, training_config, training_config.shift, training_config.std, training_config.captions)
            log_image_mlflow_temp(generated, epoch, 3, 1)
            if (epoch + 1) % 500 == 0:
                save_checkpoint(model, optimizer, epoch, "checkpoints/textconditional")
            model.train()

        lr_scheduler.step() # learning rate scheduler

        avg_epoch_loss = epoch_loss / len(train_dataloader)
        mlflow.log_metric("epoch_loss", avg_epoch_loss, step=epoch)
    
    mlflow.pytorch.log_model(model, "model")

if __name__ == "__main__":
    with mlflow.start_run():
        mlflow.log_params({
            "image_size": training_config.image_size,
            "image_channels": training_config.image_channels,
            "batch_size": training_config.train_batch_size,
            "learning_rate": training_config.learning_rate,
            "epochs": training_config.num_epochs,
            "time_steps": training_config.time_steps,
            "beta_start": training_config.beta_start,
            "beta_end": training_config.beta_end
        })

        mlflow.pytorch.autolog()
        trainUNet()




    

    
