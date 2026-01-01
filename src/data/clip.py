from transformers import CLIPTokenizer, CLIPTextModel
from ..config.train import training_config
import torch

device = training_config.device
tokenizer = CLIPTokenizer.from_pretrained("openai/clip-vit-base-patch32")
text_encoder = CLIPTextModel.from_pretrained("openai/clip-vit-base-patch32").to(device)

def generate_text_context(text_list):
    """
    text_list: list of prompt strings
    returns: tensor of text embeddings (batch_size, seq_len, hidden_dim)
    """
    inputs = tokenizer(text_list, padding="max_length", truncation=True, max_length=77, return_tensors="pt")
    input_ids = inputs.input_ids.to(device)
    attention_mask = inputs.attention_mask.to(device)

    with torch.no_grad():
        outputs = text_encoder(input_ids=input_ids, attention_mask=attention_mask)
        # outputs.last_hidden_state shape: (batch_size, seq_len, hidden_dim)
        return outputs.last_hidden_state
