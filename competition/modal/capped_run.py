"""Runs a script with this process's CUDA allocations capped at HALO_MEMORY_CAP_GIB (default 72), so an allocation past it
raises out-of-memory here instead of crowding the card. Usage: capped_run.py <script> [args...]."""

import logging
import os
import runpy
import sys

import torch

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

cap_gib = float(os.environ.get("HALO_MEMORY_CAP_GIB", "72"))
total = torch.cuda.get_device_properties(torch.cuda.current_device()).total_memory
torch.cuda.set_per_process_memory_fraction(min(1.0, cap_gib * 2**30 / total))
sys.argv = sys.argv[1:]
try:
    runpy.run_path(sys.argv[0], run_name="__main__")
finally:
    logger.info(
        "cuda peak allocated %.2f GiB, reserved %.2f GiB, cap %s GiB",
        torch.cuda.max_memory_allocated() / 2**30,
        torch.cuda.max_memory_reserved() / 2**30,
        cap_gib,
    )
