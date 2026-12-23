"""Developmental "visual diet" transforms: Gaussian blur, then reduced colour saturation."""
import math

from torchvision.transforms import functional as TF


def apply_diet(img, sigma=0.0, saturation=1.0):
    """
    img: (C, H, W) float tensor in [0, 1], already resized to the model's input size.
    sigma: Gaussian blur standard deviation in pixels of the resized frame (0 = sharp).
    saturation: 1 = full colour, 0 = greyscale. The result always has 3 channels.
    """
    if sigma > 0:
        k = 2 * int(math.ceil(3 * sigma)) + 1
        img = TF.gaussian_blur(img, [k, k], [sigma, sigma])
    if saturation < 1:
        img = TF.adjust_saturation(img, saturation)
    return img
