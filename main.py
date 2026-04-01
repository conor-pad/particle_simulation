# main.py
import os
import warnings
import logging

# Essential environment variables for M2 Mac
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
warnings.filterwarnings("ignore", message=".*resized since it had shape.*")
warnings.filterwarnings("ignore", category=UserWarning)
logging.getLogger("torch").setLevel(logging.ERROR)
logging.getLogger("torch._dynamo").setLevel(logging.ERROR)
warnings.filterwarnings("ignore")


import torch
import config as cfg
from physics import setup_physics
from loop import run_simulation
from plotting import generate_plots

def main():
    # 1. Initialize PyTorch tensors and parameters
    device, state = setup_physics(cfg)

    # 2. Run the simulation
    results = run_simulation(state, cfg, device)

    # 3. Generate the MP4s and PNGs
    generate_plots(*results, cfg)

    print("All processes complete!")

if __name__ == "__main__":
    main()