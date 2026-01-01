import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class AttentionBlock(nn.Module):
    def __init__(self, channels, hidden_dims, num_heads=4):
        super().__init__()
        self.norm = nn.GroupNorm(32, channels)
        self.q_proj = nn.Linear(channels, hidden_dims)
        self.kv_proj = nn.Linear(hidden_dims, hidden_dims)
        self.attn = nn.MultiheadAttention(hidden_dims, num_heads, batch_first=True)
        self.proj = nn.Conv2d(hidden_dims, channels, 1)

    def forward(self, x, context=None):
        """
        x: [B, C, H, W]  -> image features
        context: [B, N, C] -> optional text embeddings (sequence length N, same embed dim as channels)
                  If None, will do self-attention
        """
        B, C, H, W = x.shape

        h = self.norm(x)  # [B, C, H, W]

        h = h.view(B, C, H * W).permute(0, 2, 1)  # [B, HW, C]

        q = self.q_proj(h)
        if context is None:
            k = v = q # Self-attention
        else:
            # Cross-attention: K, V come from text
            # Make sure text embeddings are [B, N, C]
            k = v = self.kv_proj(context)

        # Q from image, K/V from image or text
        attn_out, _ = self.attn(q, k, v)  # [B, HW, C]

        # Reshape back to image
        attn_out = attn_out.permute(0, 2, 1).view(B, -1, H, W)

        # Project and residual connection
        out = x + self.proj(attn_out)

        return out

class DownConv(nn.Module):
    """ 
    conv - BatchNorm - ReLu 
    """

    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.DownConv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.GroupNorm(num_groups=8, num_channels=out_channels),
            nn.GELU()
        )
    
    def forward(self, x):
        return self.DownConv(x)


class TimeEmbedding(nn.Module):
    """
    Sinusoidal time embedding + optional MLP projection.
    Used in diffusion models to encode the noise timestep.
    """
    def __init__(self, embedding_dim: int, mlp_dim: int = None):
        """
        Args:
            embedding_dim (int): Size of the sinusoidal embedding (must be even).
            mlp_dim (int): Optional hidden size for projecting with MLP. If None, no MLP is used.
        """
        super().__init__()
        assert embedding_dim % 2 == 0, "embedding_dim must be even"
        self.embedding_dim = embedding_dim

        # Optional MLP projection
        if mlp_dim is not None:
            self.mlp = nn.Sequential(
                nn.Linear(embedding_dim, mlp_dim),
                nn.GELU()
            )
            self.output_dim = mlp_dim
        else:
            self.mlp = None
            self.output_dim = embedding_dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        """
        Args:
            t (Tensor): Shape (batch_size,) — scalar timesteps.
        Returns:
            Tensor: Shape (batch_size, embedding_dim or mlp_dim)
        """
        half_dim = self.embedding_dim // 2
        device = t.device

        # Compute sinusoidal encoding
        emb = math.log(10000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=device) * -emb)
        emb = t[:, None].float() * emb[None, :]  # [B, D/2]
        emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=-1)  # [B, D]

        # Optional MLP projection
        if self.mlp:
            emb = self.mlp(emb)
        return emb



class DoubleDownConv(nn.Module):
    """ 
    Conv - time embedding - Conv 
    """

    def __init__(self, in_channels, out_channels, time_emb_dim):
        super().__init__()
        self.conv1 = DownConv(in_channels, out_channels)
        self.time_mlp = nn.Sequential(
            nn.Linear(time_emb_dim, out_channels),
            nn.GELU()
        )
        self.conv2 = DownConv(out_channels, out_channels)

    def forward(self, x, t, ):
        x = self.conv1(x)
        t_emb = self.time_mlp(t)
        x = x + t_emb[(...,) + (None, ) * 2] 
        x = self.conv2(x)

        return x
    
class DownSample(nn.Module):
    """
    Down sample the DoubleDownConv block
    Used strided convolution, learn better downsampling filter
    """

    def __init__(self, in_channels, out_channels, time_emb_dim):
        super().__init__()
        self.doubleConv = DoubleDownConv(in_channels, out_channels, time_emb_dim)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
    
    def forward(self, x, t):
        xp = self.doubleConv(x, t)
        x = self.pool(xp)

        return x, xp
    
class DownSample_attention(nn.Module):
    """
    Down sample the DoubleDownConv block
    Used strided convolution, learn better downsampling filter
    """

    def __init__(self, in_channels, out_channels, time_emb_dim, hidden_dim):
        super().__init__()
        self.doubleConv = DoubleDownConv(in_channels, out_channels, time_emb_dim)
        self.attention = AttentionBlock(out_channels, hidden_dim)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
    
    def forward(self, x, t, context=None):
        xp = self.doubleConv(x, t)
        xp = self.attention(xp, context)
        x = self.pool(xp)

        return x, xp


class Bottle_neck(nn.Module):
    """
    Bootleneck
    """
    def __init__(self, in_channels, out_channels, time_emb_dim):
        super().__init__()
        self.doubleConv = DoubleDownConv(in_channels, out_channels, time_emb_dim)
    
    def forward(self, x, t):
        return self.doubleConv(x, t)
    
class Self_Bottle_neck(nn.Module):
    """
    Bootleneck
    """
    def __init__(self, in_channels, out_channels, time_emb_dim, hidden_dim):
        super().__init__()
        self.conv1 = DownConv(in_channels, out_channels)
        self.time_mlp = nn.Sequential(
            nn.Linear(time_emb_dim, out_channels),
            nn.GELU()
        )
        self.attention = AttentionBlock(out_channels, hidden_dim)
        self.conv2 = DownConv(out_channels, out_channels)
        self.doubleConv = DoubleDownConv(in_channels, out_channels, time_emb_dim)
    
    def forward(self, x, t, context = None):
        x = self.conv1(x)
        t_emb = self.time_mlp(t)
        x = x + t_emb[(...,) + (None, ) * 2] 
        x = self.attention(x, context)
        x = self.conv2(x)

        return x
    

class UpConv(nn.Module):
    """ 
    conv - BatchNorm - ReLu 
    """

    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.upConv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.GroupNorm(num_groups=8, num_channels=out_channels),
            nn.GELU()
        )
    
    def forward(self, x):
        return self.upConv(x)

class DoubleUpConv(nn.Module):
    """ 
    Conv - time embedding - Conv 
    """

    def __init__(self, in_channels, out_channels, time_emb_dim, context_dim = None):
        super().__init__()
        self.conv1 = UpConv(in_channels, out_channels)
        self.time_mlp = self.time_mlp = nn.Sequential(
            nn.Linear(time_emb_dim, out_channels),
            nn.GELU()
        )
        self.conv2 = UpConv(out_channels, out_channels)

        if context_dim is not None:
            self.attention = AttentionBlock(out_channels, context_dim)
        else:
            self.attention = None

    def forward(self, x, t, context=None):
        x = self.conv1(x)
        t_emb = self.time_mlp(t)
        x = x + t_emb[(...,) + (None, ) * 2] 
        x = self.conv2(x)

        if self.attention is not None and context is not None:
            x = self.attention(x, context)
        return x
    
class UpSample(nn.Module):
    """
    Upsample the input, concat the connection and pass to DoubleUpConv
    Size of output of pooling and residual connection should be same
    """

    def __init__(self, in_channels, out_channels, time_emb_dim, context_dim = None):
        super().__init__()
        self.pool = nn.ConvTranspose2d(in_channels, in_channels//2, 4, 2, 1)
        self.doubleConv = DoubleUpConv(in_channels, out_channels, time_emb_dim, context_dim)
    
    def forward(self, x, residual_x, t, context=None):
        x = self.pool(x)
        x = torch.cat((x, residual_x), dim=1)
        x = self.doubleConv(x, t, context)

        return x

# intial = nn.Conv2d(num_class, 64)
# output_layer = nn.Conv2d(64, num_class)

    

