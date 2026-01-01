import argparse
import os
import torch
from torchvision import utils as vutils
from torchvision import transforms
import numpy as np
from PIL import Image
from ..config.train import training_config
from ..data.loader import get_loader

def load_images_from_folder(folder, max_images=8, image_size=256, device = training_config.device):
    images = []
    tfm = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize([0.5]*3, [0.5]*3)
    ])
    for fname in os.listdir(folder):
        if fname.endswith(('.jpg', '.png', '.jpeg')):
            img = Image.open(os.path.join(folder, fname)).convert('RGB')
            images.append(tfm(img))
        if len(images) == max_images:
            break
    
    if images:
        return torch.stack(images)
    else:
        raise FileNotFoundError(f"No image files found in {folder}")
    

@torch.no_grad()
def get_random_test_images_from_dataset(config, max_images=5):
    loader = get_loader(config)
    for batch in loader:
        images = batch["images"][:max_images]
        return images.to(config.device)

@torch.no_grad()
def test_and_save_vae_samples(vae, test_images, output_path, device='cpu', return_image = False):
    """
    test_images: torch.Tensor, shape [B, C, H, W], normalized to [-1, 1]
    Saves: a grid with originals & recons stacked.
    """
    vae.eval()
    test_images = test_images.to(device)
    with torch.no_grad():
        recons, _, _ = vae(test_images)
    all_images = torch.cat([test_images, recons], dim=0)
    grid = vutils.make_grid(
        all_images, nrow=test_images.shape[0],
        normalize=True, value_range=(-1,1))
    vutils.save_image(grid, output_path)
    print(f"[VAE] Saved recon samples to {output_path}")

    if return_image:
        # Convert tensor to PIL Image
        grid_np = grid.permute(1, 2, 0).cpu().numpy()  # CHW -> HWC
        grid_np = (grid_np * 255).astype(np.uint8)
        pil_image = Image.fromarray(grid_np)
        return pil_image
    
    return None

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=str, required=True, help="Path to VAE checkpoint (.pth)")
    parser.add_argument("--test_folder", type=str, default=None, help="Folder with images, If not select random from dataset")
    parser.add_argument("--out", type=str, default="figures/test_output/vae_recon_test.png", help="Where to save grid")
    parser.add_argument("--image_size", type=int, default=training_config.image_size)
    parser.add_argument("--latent_channels", type=int, default=training_config.latent_channels)
    parser.add_argument("--max_images", type=int, default=2)
    parser.add_argument("--gpu", default=training_config.device, help="Use CUDA device, e.g. 0")
    parser.add_argument("--model_class", type=str, default="VAE", help="Model class (must be in scope)")

    args = parser.parse_args()
    device = training_config.device

    # Dynamically import your VAE -- assumes your model class is in "vae_model.py"
    from ..model.vae import VAE  # Add your custom model names here as needed

    cls = eval(args.model_class)
    vae = cls(in_channels=training_config.image_channels, latent_channels=args.latent_channels)
    check_point = torch.load(args.ckpt, map_location=training_config.device)
    vae.load_state_dict(check_point['model_state_dict'])
    vae.to(device)

    if args.test_folder:
        images = load_images_from_folder(args.test_folder, max_images=args.max_images, image_size=args.image_size, device=device)
    else:
        print("No test folder provided. Using random samples from dataset...")
        images = get_random_test_images_from_dataset(training_config, max_images=args.max_images)
    test_and_save_vae_samples(vae, images, args.out, device=device)

if __name__ == "__main__":
    main()