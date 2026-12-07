"""Seeded simulated low-light/IR transformation and optional preview-grid CLI."""
import random
import numpy as np
from PIL import Image
from common import main_config, get_logger

def simulate_night(img, seed=42):
    rng=random.Random(seed); np_rng=np.random.default_rng(seed)
    gamma=rng.uniform(1.8,2.8)
    lut=[round(255*((i/255)**gamma)) for i in range(256)]
    dark=img.convert("RGB").point(lut*3)
    arr=np.asarray(dark,dtype=np.int16)
    # Integer uniform perturbation is a fast, seeded approximation of sensor noise.
    noise=np_rng.integers(-7,8,size=arr.shape,dtype=np.int16)
    out=Image.fromarray(np.clip(arr+noise,0,255).astype("uint8"))
    if rng.random()<0.45: out=out.convert("L").convert("RGB")
    return out

def main():
    cfg=main_config(); log=get_logger("augment",cfg)
    log.info("simulate_night(img) is available for pipeline use; standalone invocation requires records in data/processed")
if __name__=="__main__": main()
