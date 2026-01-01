import torch
import lpips
import torch.nn as nn
import torch.nn.functional as F

class ResBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.BatchNorm2d(channels),
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.relu(x + self.block(x))

class SelfAttention(nn.Module):
    def __init__(self, in_dim):
        super().__init__()
        self.query = nn.Conv2d(in_dim, in_dim//8, 1)
        self.key   = nn.Conv2d(in_dim, in_dim//8, 1)
        self.value = nn.Conv2d(in_dim, in_dim, 1)
        self.gamma = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        B, C, H, W = x.size()
        q = self.query(x).view(B, -1, H*W)              # (B, C//8, N)
        k = self.key(x).view(B, -1, H*W)                # (B, C//8, N)
        attn = torch.bmm(q.permute(0,2,1), k)           # (B, N, N)
        attn = torch.softmax(attn, dim=-1)

        v = self.value(x).view(B, -1, H*W)              # (B, C, N)
        out = torch.bmm(v, attn.permute(0,2,1))         # (B, C, N)
        out = out.view(B, C, H, W)

        return self.gamma * out + x

class ColorAwareLoss(nn.Module):
    """Loss function that better handles color reproduction"""
    def __init__(self, device):
        super(ColorAwareLoss, self).__init__()
        self.device = device
        
        # Perceptual loss using LPIPS (much better than VGG)
        self.lpips_loss = lpips.LPIPS(net='alex', verbose=False).to(device)
        
        # Color space conversion for better color handling
        # Fixed: Move matrix to device properly
        rgb_to_lab_matrix = torch.tensor([
            [0.4124564, 0.3575761, 0.1804375],
            [0.2126729, 0.7151522, 0.0721750],
            [0.0193339, 0.1191920, 0.9503041]
        ], dtype=torch.float32, device=device)
        
        self.register_buffer('rgb_to_lab_matrix', rgb_to_lab_matrix)
        
    def rgb_to_lab(self, rgb):
        """Convert RGB to LAB color space for better perceptual color loss"""
        # Ensure input is on the same device
        rgb = rgb.to(self.device)
        
        # Normalize if needed
        rgb_norm = rgb / 255.0 if rgb.max() > 1 else rgb
        
        # Ensure matrix is on the same device
        matrix = self.rgb_to_lab_matrix.to(rgb.device)
        
        # Convert: B x C x H x W -> B x H x W x C -> matmul -> B x H x W x C -> B x C x H x W
        rgb_hw = rgb_norm.permute(0, 2, 3, 1)  # B x H x W x C
        xyz_hw = torch.matmul(rgb_hw, matrix.T)  # B x H x W x 3
        xyz = xyz_hw.permute(0, 3, 1, 2)  # B x 3 x H x W
        
        return xyz
    
    def forward(self, recon, target, mu, logvar, epoch=0):
        # Ensure all tensors are on the same device
        recon = recon.to(self.device)
        target = target.to(self.device)
        mu = mu.to(self.device)
        logvar = logvar.to(self.device)
        
        batch_size = target.size(0)
        
        # 1. Pixel-wise loss (L1 + L2 combination)
        l1_loss = F.l1_loss(recon, target, reduction='sum')
        l2_loss = F.mse_loss(recon, target, reduction='sum')
        pixel_loss = 0.7 * l1_loss + 0.3 * l2_loss
        
        # 2. Perceptual loss (LPIPS) - much better for textures and details
        try:
            # Resize to 256x256 for LPIPS efficiency
            target_resized = F.interpolate(target, size=(256, 256), mode='bilinear', align_corners=False)
            recon_resized = F.interpolate(recon, size=(256, 256), mode='bilinear', align_corners=False)
            
            # Normalize to [-1, 1] for LPIPS
            target_norm = target_resized * 2.0 - 1.0
            recon_norm = recon_resized * 2.0 - 1.0
            
            perceptual_loss = self.lpips_loss(recon_norm, target_norm).sum()
        except Exception as e:
            print(f"LPIPS error: {e}, using MSE instead")
            perceptual_loss = F.mse_loss(recon, target, reduction='sum')
        
        # 3. Color consistency loss in LAB space
        try:
            target_lab = self.rgb_to_lab(target)
            recon_lab = self.rgb_to_lab(recon)
            color_loss = F.mse_loss(target_lab, recon_lab, reduction='sum')
        except Exception as e:
            print(f"LAB conversion error: {e}, using RGB color loss")
            color_loss = F.mse_loss(recon, target, reduction='sum')
        
        # 4. High-frequency detail loss
        def get_high_freq(x):
            # Simple high-pass filter using convolution
            kernel = torch.tensor([[[[-1, -1, -1], 
                                   [-1,  8, -1], 
                                   [-1, -1, -1]]]]).float().to(x.device)
            kernel = kernel.repeat(x.size(1), 1, 1, 1)
            return F.conv2d(x, kernel, padding=1, groups=x.size(1))
        
        target_hf = get_high_freq(target)
        recon_hf = get_high_freq(recon)
        detail_loss = F.mse_loss(recon_hf, target_hf, reduction='sum')
        
        # 5. KL divergence with annealing and free bits
        beta_max = 0.4
        beta = 0.001 * min(beta_max, epoch / 300.0)  # Gradually increase beta
        beta = 0 if epoch < 100 else beta
        
        # Free bits to prevent posterior collapse
        kl_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
        free_bits = 2.0  # Allow some information per latent dimension
        kl_per_dim = kl_loss / (batch_size * mu.size(1) * mu.size(2) * mu.size(3))
        kl_loss = torch.clamp(kl_per_dim, min=free_bits) * (batch_size * mu.size(1) * mu.size(2) * mu.size(3))
        
        # Combine losses with adaptive weights
        total_loss = (pixel_loss + 
                     1.2 * perceptual_loss + 
                     1.2 * color_loss + 
                     0.6 * detail_loss + 
                     beta * kl_loss)
        
        return {
            'total_loss': total_loss,
            'pixel_loss': pixel_loss,
            'perceptual_loss': perceptual_loss,
            'color_loss': color_loss,
            'detail_loss': detail_loss,
            'kl_loss': kl_loss,
            'beta': beta
        }


class VAE(nn.Module):
    def __init__(self, in_channels=3, latent_channels = 4):
        super().__init__()

         # Encoder with residual blocks
        self.encoder_conv1 = nn.Conv2d(in_channels, 32, kernel_size=4, stride=2, padding=1)  # 512 -> 256
        self.encoder_conv2 = nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1)  # 256 -> 128
        self.encoder_conv3 = nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1)  # 128 -> 64
        
        # Residual blocks in encoder
        self.encoder_res1 = ResBlock(64)
        self.encoder_res2 = ResBlock(128)
        
        self.encoder_final = nn.Conv2d(128, latent_channels * 2, 1)
        
        # Decoder with residual blocks
        self.decoder_conv1 = nn.Conv2d(latent_channels, 128, 3, 1, 1)
        self.decoder_res1 = ResBlock(128)
        
        # Interpolate-upsample + Conv combination instead of ConvTranspose2d
        self.decoder_conv_up1 = nn.Conv2d(128, 64, 3, padding=1)
        self.decoder_res2 = ResBlock(64)

        self.decoder_conv_up2 = nn.Conv2d(64, 32, 3, padding=1)
        self.decoder_res3 = ResBlock(32)

        self.decoder_out_conv = nn.Conv2d(32, in_channels, 3, padding=1)
        self.selu = nn.SiLU()
        self.tanh = nn.Tanh()

    def reparam(self, mu, logvar):
        std = (0.5 * logvar).exp()
        eps = torch.randn_like(std)
        return mu + eps * std

    def encode(self, x):
        # Encoder forward pass with residual blocks
        x = self.selu(self.encoder_conv1(x))  # -> 32 channels
        x = self.selu(self.encoder_conv2(x))  # -> 64 channels
        x = self.encoder_res1(x)  # Residual block at 64 channels
        x = self.selu(self.encoder_conv3(x))  # -> 128 channels
        x = self.encoder_res2(x)  # Residual block at 128 channels
        h = self.encoder_final(x)  # -> latent_channels * 2
        
        mu, logvar = h.chunk(2, dim=1)
        return mu, logvar
    
    def decode(self, z):
        x = self.selu(self.decoder_conv1(z))  # Channel change: latent -> 128
        x = self.decoder_res1(x)              # Feature refinement at 128 channels
        
        x = F.interpolate(x, scale_factor=2, mode='bilinear', align_corners=False)
        x = self.selu(self.decoder_conv_up1(x))
        x = self.decoder_res2(x)

        x = F.interpolate(x, scale_factor=2, mode='bilinear', align_corners=False)
        x = self.selu(self.decoder_conv_up2(x))
        x = self.decoder_res3(x)

        x = F.interpolate(x, scale_factor=2, mode='bilinear', align_corners=False)
        x = self.tanh(self.decoder_out_conv(x))
        return x

    def forward(self, x):
        mu, logvar = self.encode(x) # [B, 4]
        z = self.reparam(mu, logvar)
        x_hat = self.decode(z)
        return x_hat, mu, logvar

# if __name__ == "__main__":
#     # Example batch: (batch, channels, height, width)
#     x = torch.randn(4, 3, 256, 256)
#     vae = VAE(input_channels=3, latent_dim=256)
#     x_reconstructed, mu, logvar = vae(x)
#     print("Reconstructed:", x_reconstructed.shape)
#     print("mu:", mu.shape)
#     print("logvar:", logvar.shape)