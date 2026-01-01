from transformers import BlipProcessor, BlipForConditionalGeneration
from PIL import Image
import torch
from loader import get_loader

processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-large")
model = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-large").to("cuda")

dataloader = get_loader()
image = Image.open("butterfly.jpg").convert("RGB")
inputs = processor(image, return_tensors="pt").to("cuda")
out = model.generate(**inputs)
caption = processor.decode(out[0], skip_special_tokens=True)

print(caption)  # e.g., "a close-up of an orange and black butterfly on a flower"
