import torch
import torch.nn as nn
import torch.nn.functional as F

from ..model.UnetLayers import DoubleDownConv, DoubleUpConv, AttentionBlock, Bottle_neck, DownSample, DownSample_attention, TimeEmbedding, UpSample
from ..model.UnetLayers import Self_Bottle_neck

class UNet(nn.Module):
    def __init__(self, image_size, input_channels):
        super().__init__()
        image_channels = input_channels
        down_channels = (64, 128, 256, 512, 1024)
        up_channels = (1024, 512, 256, 128, 64)
        out_dim = 3
        time_emb_dim = 32

        self.time_mlp = TimeEmbedding(time_emb_dim, time_emb_dim)
        # self.init_conv = nn.Conv2d(image_channels, down_channels[0], kernel_size=3, padding=1)

        self.down_sample1 = DownSample(image_channels, 64, time_emb_dim)
        self.down_sample2 = DownSample(64, 128, time_emb_dim)
        self.down_sample3 = DownSample_attention(128, 256, time_emb_dim)
        # self.down_sample4 = DownSample_attention(256, 512, time_emb_dim)

        # self.bottleNeck = Bottle_neck(512, 1024, time_emb_dim)
        # self.bottleNeck = Bottle_neck(256, 512, time_emb_dim)
        self.bottleNeck = Self_Bottle_neck(256, 512, time_emb_dim)

        # self.up_sample4 = UpSample(1024, 512, time_emb_dim)
        self.up_sample3 = UpSample(512, 256, time_emb_dim, 256)
        self.up_sample2 = UpSample(256, 128, time_emb_dim)
        self.up_sample1 = UpSample(128, 64, time_emb_dim)

        self.output = nn.Conv2d(64, image_channels, 1)


    def forward(self, x, timesteps):

        time_embed = self.time_mlp(timesteps)

        x, xp1 = self.down_sample1(x, time_embed)   # (64, 32, 32)
        x, xp2 = self.down_sample2(x, time_embed)   # (128, 16, 16)
        x, xp3 = self.down_sample3(x, time_embed)   # (256, 8, 8)
        # x, xp4 = self.down_sample4(x, time_embed)   # (512, 4, 4)

        x = self.bottleNeck(x, time_embed)  # (1024, 4, 4)
        x = self.attention(x)

        # x = self.up_sample4(x, xp4, time_embed) # (512, 8, 8)
        x = self.up_sample3(x, xp3, time_embed) # (256, 16, 16)
        x = self.up_sample2(x, xp2, time_embed) # (128, 32, 32)
        x = self.up_sample1(x, xp1, time_embed) # (64, 64, 64)

        x = self.output(x)

        return x
    


class UnetTextCond(nn.Module):
    def __init__(self, image_size, input_channels, base_channels = 64, time_emb_dim = 32, num_heads = 4, hidden_dim = 512):
        super().__init__()

        self.time_mlp = TimeEmbedding(time_emb_dim, time_emb_dim)

        self.down_sample1 = DownSample(input_channels, base_channels, time_emb_dim)
        self.down_sample2 = DownSample(base_channels, base_channels * 2, time_emb_dim)
        self.down_sample3 = DownSample_attention(base_channels * 2, base_channels * 4, time_emb_dim, hidden_dim)

        self.bottleNeck = Self_Bottle_neck(base_channels * 4, base_channels * 8, time_emb_dim, hidden_dim)

        self.up_sample3 = UpSample(base_channels * 8, base_channels * 4, time_emb_dim, hidden_dim)
        self.up_sample2 = UpSample(base_channels * 4, base_channels * 2, time_emb_dim)
        self.up_sample1 = UpSample(base_channels * 2, base_channels, time_emb_dim)

        self.output = nn.Conv2d(64, input_channels, 1)

    def forward(self, x, timesteps, context):

        time_embed = self.time_mlp(timesteps)

        x, xp1 = self.down_sample1(x, time_embed)   # (64, 32, 32)
        x, xp2 = self.down_sample2(x, time_embed)   # (128, 16, 16)
        x, xp3 = self.down_sample3(x, time_embed, context)   # (256, 8, 8)
        # x, xp4 = self.down_sample4(x, time_embed)   # (512, 4, 4)

        x = self.bottleNeck(x, time_embed, context)  # (1024, 4, 4)

        # x = self.up_sample4(x, xp4, time_embed) # (512, 8, 8)
        x = self.up_sample3(x, xp3, time_embed, context) # (256, 16, 16)
        x = self.up_sample2(x, xp2, time_embed) # (128, 32, 32)
        x = self.up_sample1(x, xp1, time_embed) # (64, 64, 64)

        x = self.output(x)

        return x




        


# model = UNet(2, 2)
# print("Num params: ", sum(p.numel() for p in model.parameters()))
# print(model)











