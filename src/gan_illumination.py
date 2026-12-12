"""Central-frame illumination measurements shared by the audit and GAN screening."""

import numpy as np


def illumination_metrics(image, *, rgb=False):
    import cv2

    h, w = image.shape[:2]
    content = image[int(h * .1):int(h * .9), int(w * .05):int(w * .95)]
    if not content.size:
        raise ValueError("Empty central image region")
    gray = cv2.cvtColor(content, cv2.COLOR_RGB2GRAY if rgb else cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(content, cv2.COLOR_RGB2HSV if rgb else cv2.COLOR_BGR2HSV)
    saturation = hsv[:, :, 1]
    return {
        "mean_brightness": float(gray.mean()),
        "median_brightness": float(np.median(gray)),
        "contrast": float(gray.std()),
        "mean_saturation": float(saturation.mean()),
        "dark_pixel_pct": float((gray < 40).mean() * 100),
        "bright_pixel_pct": float((gray > 200).mean() * 100),
        "low_saturation_pct": float((saturation < 15).mean() * 100),
    }
