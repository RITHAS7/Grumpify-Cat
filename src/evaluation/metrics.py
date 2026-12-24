from skimage.metrics import structural_similarity
import numpy as np


def calculate_mae(original, reconstructed):
    score = np.abs(original - reconstructed).mean()
    return score

def calculate_psnr(original, reconstructed):
    max = 1
    mse = ((original - reconstructed) ** 2).mean()   
    if mse == 0:
        return float('inf')
    psnr = 10 * np.log10(max ** 2 / mse)
    return psnr

def calculate_ssim(original, reconstructed):
    score = structural_similarity(
        original,
        reconstructed,
        channel_axis=-1,
        data_range=1.0
    )
    return score