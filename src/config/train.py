import torch
from dataclasses import dataclass, field

@dataclass
class TrainingConfig:
    image_size = 512
    image_channels = 3
    latent_channels = 4

    train_batch_size = 8
    eval_batch_size = 2
    hidden_size = 512

    learning_rate = 1e-4 # 2e-4
    lr_warmup_steps = 500
    num_epochs = 3000
    time_steps = 1000
    dtype = torch.float32
    dataset = "huggan/smithsonian_butterflies_subset"
    device = "cuda:1" if torch.cuda.is_available() else "cpu"

    # Add beta schedule
    beta_start = 1e-4
    beta_end = 0.02

    # Move to device (important)
    betas: torch.Tensor = field(init=False)
    alphas: torch.Tensor = field(init=False)
    alphas_cumprod: torch.Tensor = field(init=False)

    def __post_init__(self):
        self.betas = self.get_beta_schedule(self.time_steps).to(self.device)
        self.alphas = (1.0 - self.betas).to(self.device)
        self.alphas_cumprod = torch.cumprod(self.alphas, dim=0).to(self.device) 

    def get_beta_schedule(self, timesteps):
        return torch.linspace(self.beta_start, self.beta_end, timesteps)
    
    std = torch.tensor([[[[0.7647]],
                     [[0.7362]],
                     [[0.8301]],
                     [[2.3292]]]])

    shift = torch.tensor([[[[ 0.3675]],
                       [[-0.1458]],
                       [[-0.3212]],
                       [[ 0.6956]]]])

    captions = [
        "Create an illustration of a butterfly with a predominantly yellow body and wings, featuring large, rounded wings with intricate black and white patterns. The wings should have a mix of solid black spots and irregularly shaped white patches, creating a striking contrast. The butterfly should have a delicate, slender body with visible antennae.",
        "Create an illustration of a butterfly with black wings adorned with white spots and stripes, featuring a unique wing shape that is elongated and slightly curved at the tips. The butterfly should have a prominent, slender body with a hint of yellow near the base of its wings."
    ]


training_config = TrainingConfig()