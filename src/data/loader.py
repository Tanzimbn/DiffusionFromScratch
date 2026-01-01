from datasets import load_dataset, Image
from torchvision import transforms
from torch.utils.data import DataLoader, Dataset
from transformers import BlipProcessor, BlipForConditionalGeneration
from transformers import Qwen2_5_VLForConditionalGeneration, AutoTokenizer, AutoProcessor
from qwen_vl_utils import process_vision_info
import torch
from ..config.train import training_config
from tqdm import tqdm
import json
from ..data.clip import generate_text_context

class CaptioningDataset(Dataset):
    def __init__(self, hf_dataset, image_size, device=training_config.device):
        self.dataset = hf_dataset
        self.device = device

        self.processor = AutoProcessor.from_pretrained("Qwen/Qwen2.5-VL-3B-Instruct")
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained("Qwen/Qwen2.5-VL-3B-Instruct", torch_dtype="auto").to(device)
        self.model.eval()

        # Image transform used for your VAE training (normalizes to [-1,1])
        self.image_transform = transforms.Compose(
            [
                transforms.Resize((image_size, image_size)),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
            ]
        )

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        example = self.dataset[idx]
        image = example["image"].convert("RGB")

        # Apply VAE image preprocessing
        image_tensor = self.image_transform(image)

        # Prepare messages for Qwen captioning
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": "Give a prompt to generate this type butterfly mentioning color, wing shape, and distinctive markings."},
                ],
            }
        ]

        # Prepare inputs for Qwen2.5-VL
        text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        image_inputs, video_inputs = process_vision_info(messages)
        inputs = self.processor(
            text=[text],
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt",
        )
        inputs = inputs.to(self.device)

        with torch.no_grad():
            generated_ids = self.model.generate(**inputs, max_new_tokens=128)

        # Trim prompt tokens from generated ids
        generated_ids_trimmed = [
            out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
        ]

        caption = self.processor.batch_decode(
            generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )[0]  # take first caption string

        return {"images": image_tensor, "texts": caption}


class ImageOnlyDataset(Dataset):
    def __init__(self, hf_dataset, image_size):
        self.dataset = hf_dataset
        self.image_transform = transforms.Compose(
            [
                transforms.Resize((image_size, image_size)),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                transforms.Normalize([0.5]*3, [0.5]*3),
            ]
        )

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        example = self.dataset[idx]
        image = example["image"].convert("RGB")
        image_tensor = self.image_transform(image)
        return {"images": image_tensor}


def generate_and_save_captions(config, save_path="src/data/captions.json"):
    hf_dataset = load_dataset(config.dataset, split="train")
    dataset = CaptioningDataset(hf_dataset, config.image_size, config.device)

    captions_cache = {}
    for idx in tqdm(range(len(dataset))):
        item = dataset[idx]
        caption = item["texts"]
        captions_cache[idx] = caption

    # Save all captions indexed by dataset idx
    with open(save_path, "w") as f:
        json.dump(captions_cache, f)
    print(f"Saved captions to {save_path}")


class CachedCaptionDataset(Dataset):
    def __init__(self, hf_dataset, vae = None, captions_path="src/data/captions.json", image_size=training_config.image_size):
        self.dataset = hf_dataset
        self.vae = vae.to(training_config.device).eval()
        with open(captions_path, "r") as f:
            self.captions_cache = json.load(f)

        self.image_transform = transforms.Compose(
            [
                transforms.Resize((image_size, image_size)),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                transforms.Normalize([0.5]*3, [0.5]*3),
            ]
        )
        
        self.std = torch.tensor([[[[0.7647]],
                     [[0.7362]],
                     [[0.8301]],
                     [[2.3292]]]]).to(training_config.device)

        self.shift = torch.tensor([[[[ 0.3675]],
                       [[-0.1458]],
                       [[-0.3212]],
                       [[ 0.6956]]]]).to(training_config.device)

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        example = self.dataset[idx]
        image = example["image"].convert("RGB")
        image_tensor = self.image_transform(image).unsqueeze(0).to(training_config.device)

        with torch.no_grad():
            mu, logvar = self.vae.encode(image_tensor)
            latent = mu
            latent = (latent - self.shift) / (self.std + 1e-6)

        caption = self.captions_cache.get(str(idx), "")  # JSON keys are strings
        return {"images": latent.squeeze(0), "texts": generate_text_context(caption).squeeze(0)}


def get_loader(config, use_caption = False, cached = None, vae = None):
    hf_dataset = load_dataset(config.dataset, split="train")

    if use_caption:
        if cached is None:
            dataset = CaptioningDataset(hf_dataset, config.image_size, config.device)
        else:
            dataset = CachedCaptionDataset(hf_dataset, vae, cached)
    
    else:
        dataset = ImageOnlyDataset(hf_dataset, config.image_size, config.device)

    
    loader = DataLoader(dataset, batch_size=config.train_batch_size, shuffle=True)
    return loader