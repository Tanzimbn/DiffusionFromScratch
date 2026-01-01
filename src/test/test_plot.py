import torch
import matplotlib.pyplot as plt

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