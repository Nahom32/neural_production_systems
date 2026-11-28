"""Device selection for the arithmetic experiment."""
import multiprocessing

import torch


DEVICE_CHOICES = ("auto", "cuda", "mps", "cpu")


def get_device(name: str = "auto") -> torch.device:
    """Return the torch.device to run on.

    "auto" picks CUDA if available, then Apple's MPS, then the CPU. Naming a
    device explicitly raises an error if it isn't available, rather than
    silently running somewhere slower.
    """
    if name not in DEVICE_CHOICES:
        raise ValueError(f"device must be one of {DEVICE_CHOICES}, got {name!r}")
    cuda_ok = torch.cuda.is_available()
    mps_ok = torch.backends.mps.is_available()
    if name == "auto":
        name = "cuda" if cuda_ok else "mps" if mps_ok else "cpu"
    elif name == "cuda" and not cuda_ok:
        raise RuntimeError("--device cuda was requested but CUDA is not available")
    elif name == "mps" and not mps_ok:
        raise RuntimeError("--device mps was requested but MPS is not available")
    return torch.device(name)


def default_num_workers(requested: int = 4) -> int:
    """Number of DataLoader worker processes to use by default.

    Workers are only used where Python starts subprocesses with fork (Linux).
    With spawn (macOS, Windows) each worker re-imports the main script and must
    pickle the dataset, which these training scripts don't support, so data is
    loaded in the main process instead.
    """
    return requested if multiprocessing.get_start_method() == "fork" else 0
