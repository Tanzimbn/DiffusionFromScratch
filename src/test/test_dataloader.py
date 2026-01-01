import os
import random
import torchvision.transforms.functional as F
from ..data.loader import get_loader, generate_and_save_captions
from ..config.train import training_config as config

def save_random_samples(loader, save_dir="samples", num_samples=5):
    os.makedirs(save_dir, exist_ok=True)

    batch = next(iter(loader))
    images = batch["images"]              # [B, C, H, W]
    texts = batch.get("texts", None)      # list of captions or None

    batch_size = images.size(0)
    indices = random.sample(range(batch_size), min(num_samples, batch_size))

    for i in indices:
        img = images[i]
        img = (img * 0.5) + 0.5  # unnormalize to [0,1]
        img = img.clamp(0, 1)
        pil_img = F.to_pil_image(img.cpu())

        caption = texts[i] if texts is not None else "no_caption"

        # Clean caption for filename (remove special chars and limit length)
        safe_caption = "".join(c for c in caption if c.isalnum() or c in (' ', '_')).rstrip()
        safe_caption = safe_caption[:50].replace(" ", "_")

        img_filename = f"sample_{i}_{safe_caption}.png"
        caption_filename = f"sample_{i}_{safe_caption}.txt"

        pil_img.save(os.path.join(save_dir, img_filename))

        with open(os.path.join(save_dir, caption_filename), "w") as f:
            f.write(caption)

        print(f"Saved image and caption: {img_filename}, {caption_filename}")

# loader = get_loader(config, use_caption=True)
# save_random_samples(loader, save_dir="test_samples", num_samples=1)
generate_and_save_captions(config)
