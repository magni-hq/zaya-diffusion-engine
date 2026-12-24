"""Triton kernels for the decode pass. PDL (programmatic dependent launch) is on by default; ZAYA_PDL=0 disables."""

import os

PDL = os.environ.get("ZAYA_PDL", "1") == "1"  # with weight prologues: 3.65 -> 3.31 ms/pass on B200
