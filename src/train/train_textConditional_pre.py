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
from config.train import training_config
from data.loader import get_loader
from model.Unet import UNet
from model.NoiseScheduler import forward_diffusion_sample
from diffusers.optimization import get_cosine_schedule_with_warmup
from model.UnetLayers import DownSample, UpSample, Bottle_neck 
from diffusers import AutoencoderTiny
from torch.cuda.amp import GradScaler
from torch.amp import autocast

from PIL import Image

mlflow.set_tracking_uri("http://127.0.0.1:5000")
# mlflow.set_tracking_uri("http://localhost:5005/")
mlflow.set_experiment("Tanzim-Unet_Pre_VAE_2")

"""
This part plot training given noise, predicted noise comparision
"""
def show_image_tensor(img_tensor, title="", normalize=True):
    """
    Converts a tensor to an image and displays it.
    Assumes img_tensor shape is [C, H, W].
    """
    img = img_tensor.detach().cpu()
    if normalize:
        img = img * 0.5 + 0.5  # unnormalize if in [-1,1]
    img = img.permute(1, 2, 0).numpy()  # CxHxW → HxWxC
    plt.imshow(img)
    plt.axis("off")
    plt.title(title)

def plot_diffusion_outputs(x_0, x_noisy, noise, noise_pred, vae, index=0):
    """
    Plots original image, noisy image, true noise, and predicted noise.
    All inputs are tensors of shape [B, C, H, W].
    """
    fig, axes = plt.subplots(1, 4, figsize=(16, 4))

    plt.subplot(1, 4, 1)
    show_image_tensor(vae.decode(x_0[index].to(torch.float16))["sample"], title="Original Image")

    plt.subplot(1, 4, 2)
    show_image_tensor(vae.decode(x_noisy[index].to(torch.float16))["sample"], title="Noisy Image")

    plt.subplot(1, 4, 3)
    show_image_tensor(vae.decode(noise[index].to(torch.float16))["sample"], title="True Noise", normalize=False)

    plt.subplot(1, 4, 4)
    show_image_tensor(vae.decode(noise_pred[index].to(torch.float16))["sample"], title="Predicted Noise", normalize=False)

    plt.tight_layout()
    plt.show()

"""

"""

@torch.no_grad()
def sample_ddpm(model, vae, config, shift, std):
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
        latent_unscaled = latent_unscaled.half()
        print(f"Latent value after Unet: min = {latent_unscaled.min().item()}, max = {latent_unscaled.max().item()}")
        latent_unscaled = latent_unscaled.clamp(-4.5, 4.5)
        # if latent_unscaled.min() < -4.5 or latent_unscaled.max() > 4.5:
        #     print("unnormalize before decode")
        decoded = vae.decode(latent_unscaled).sample  # extract tensor
        print(f"Latent value after vae decode: min = {decoded.min().item()}, max = {decoded.max().item()}")
        # if latent_unscaled.min() < 1 or latent_unscaled.max() > 1:
        #     print("unnormalize after decode")
        sampled = (decoded - decoded.min()) / (decoded.max() - decoded.min() + 1e-8)
        print(f"Latent value after vae decode and normalize: min = {sampled.min().item()}, max = {sampled.max().item()}")
        # sampled = decoded.clamp(-1, 1)                # clamp the tensor
        # sampled = (sampled + 1) / 2  # Normalize to [0,1]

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
    filename = f"figure/generated_image_epoch_{epoch_num:04d}.png"
    image.save(filename)
    mlflow.log_artifact(filename)


def get_loss(model, x_0, t, step, vae):
    x_noisy, noise = forward_diffusion_sample(x_0, t, training_config.device)
    noise_pred = model(x_noisy, t)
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


def save_checkpoint(model, optimizer, epoch, scaler, base_dir="checkpoints/new"):
    filename = f"checkpoint_epoch_{epoch}.pth"
    local_path = os.path.join(base_dir, filename)

    os.makedirs(base_dir, exist_ok=True)

    checkpoint = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scaler_state_dict": scaler.state_dict()
    }

    torch.save(checkpoint, local_path)
    # mlflow.log_artifact(local_path, artifact_path=base_dir)

def load_checkpoint(model, optimizer, scaler, checkpoint_path):
    checkpoint = torch.load(checkpoint_path, map_location="cpu")  # or your device

    model.load_state_dict(checkpoint["model_state_dict"])
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    scaler.load_state_dict(checkpoint["scaler_state_dict"])

    start_epoch = checkpoint["epoch"] + 1  # Resume from next epoch

    return model, optimizer, scaler, start_epoch

def trainUNet():
    train_dataloader = get_loader(training_config)
    scaler = GradScaler()

    model = UNet(training_config.image_size, training_config.latent_channels).to(training_config.device)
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
    # checkpoint_path = "checkpoints/new/checkpoint_epoch_3499.pth"
    # model, optimizer, scaler, start_epoch = load_checkpoint(model, optimizer, scaler, checkpoint_path)

    #  vae part
    vae = AutoencoderTiny.from_pretrained("madebyollin/taesd", torch_dtype=training_config.dtype).to(training_config.device)
    vae.eval()
    all_latents = []
    global_min, global_max = float("inf"), float("-inf")
    with torch.no_grad():
        for batch in train_dataloader:
            images = batch["images"].to(training_config.device).to(training_config.dtype)
            latents = vae.encode(images).latents.cpu()  # keep in CPU RAM
            # latents = (latents - vae.latent_shift) / vae.latent_magnitude
            batch_min = latents.min().item()
            batch_max = latents.max().item()

            global_min = min(global_min, batch_min)
            global_max = max(global_max, batch_max)
            all_latents.append(latents)

    print(f"Latent value before Unet: min = {global_min}, max = {global_max}")
    all_latents = torch.cat(all_latents)  # shape: [1000, C, H, W]
    std = all_latents.std(dim=[0, 2, 3], keepdim=True)
    shift_factor = all_latents.mean(dim=[0, 2, 3], keepdim=True)
    print(std)
    print(shift_factor)
    all_latents = (all_latents - shift_factor) / (std + 1e-6)
    std_temp = all_latents.std(dim=[0, 2, 3], keepdim=True)
    shift_factor_temp = all_latents.mean(dim=[0, 2, 3], keepdim=True)
    print(std_temp)
    print(shift_factor_temp)

    latent_dataset = torch.utils.data.TensorDataset(all_latents)
    latent_loader = torch.utils.data.DataLoader(latent_dataset, batch_size=training_config.train_batch_size, shuffle=True)   
    print(f"Latent value before Unet: min = {all_latents.min().item()}, max = {all_latents.max().item()}")
    print("Encoding Done!")
    for param in vae.parameters():
        param.requires_grad = False

    # need if reload a checkpoint and reset learning rate
    for param_group in optimizer.param_groups:
        param_group['lr'] = training_config.learning_rate

    for epoch in range(start_epoch, training_config.num_epochs):
        
        epoch_loss = 0.0
        
        for step, (latent_images,) in enumerate(latent_loader):
            optimizer.zero_grad()

            latent_images = latent_images.to(training_config.device).to(training_config.dtype)
            batch_size = latent_images.shape[0]

            global_step = epoch * len(train_dataloader) + step
            t = torch.randint(0, training_config.time_steps, (batch_size, ), device=training_config.device)
            # ✅ Autocast context to use float16 safely
            with autocast(training_config.device, dtype=training_config.dtype):
                loss = get_loss(model, latent_images, t, global_step, vae)
            mlflow.log_metric("train_loss", loss.item(), step=global_step)

            scaler.scale(loss).backward()

            scaler.unscale_(optimizer)
            if global_step % 100 == 0:
                log_grad_norms(model, global_step)
                

            scaler.step(optimizer)
            scaler.update()
            epoch_loss += loss.item()

            # if (epoch + 1) % 10 == 0 and step == 0:
                # print(f"Epoch {epoch} | step {step:03d} Loss: {loss.item()} ")
        
        if (epoch + 1) % 10 == 0:
            print("image coming")
            generated = sample_ddpm(model, vae, training_config, shift_factor, std)
            log_image_mlflow_temp(generated, epoch, 3, 1)
            if (epoch + 1) % 500 == 0:
                save_checkpoint(model, optimizer, epoch, scaler)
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




    

    
