"""
MedRoute AI — GPU Detection and Validation Utilities  v5.1
============================================================
- Auto-detect GPU availability with full device summary
- FP16 inference auto-configuration
- Batch inference support detection
- Memory monitoring
- Graceful CPU degradation — never crash on missing CUDA
- Comprehensive device summary at startup
"""

import os
from typing import Dict, Optional

from logger import get_logger

log = get_logger("gpu")

# Cached GPU info
_gpu_info: Optional[Dict] = None


def get_gpu_info() -> Dict:
    """Get comprehensive GPU information. Cached after first call.

    Safe against missing CUDA drivers, missing torch, or broken installs.
    """
    global _gpu_info
    if _gpu_info is not None:
        return _gpu_info

    info = {
        "gpu_available": False,
        "gpu_name": "N/A",
        "vram_total_gb": 0.0,
        "vram_free_gb": 0.0,
        "cuda_version": "N/A",
        "torch_version": "N/A",
        "fp16_supported": False,
        "batch_inference": False,
        "compute_capability": "N/A",
        "driver_version": "N/A",
        "device_count": 0,
        "mode": "CPU",
    }

    try:
        import torch
        info["torch_version"] = torch.__version__

        try:
            cuda_available = torch.cuda.is_available()
        except Exception:
            # CUDA drivers missing or broken — don't crash
            cuda_available = False
            log.warning("CUDA check failed — falling back to CPU")

        if cuda_available:
            try:
                info["gpu_available"] = True
                info["device_count"] = torch.cuda.device_count()
                info["gpu_name"] = torch.cuda.get_device_name(0)
                info["cuda_version"] = torch.version.cuda or "N/A"
                info["mode"] = "GPU"

                props = torch.cuda.get_device_properties(0)
                info["vram_total_gb"] = round(props.total_memory / (1024 ** 3), 1)
                info["compute_capability"] = f"{props.major}.{props.minor}"

                # FP16 support (compute capability >= 7.0 for efficient FP16)
                info["fp16_supported"] = props.major >= 7

                # Batch inference (need at least 4GB VRAM)
                info["batch_inference"] = info["vram_total_gb"] >= 4.0

                # Free VRAM
                try:
                    free, total = torch.cuda.mem_get_info(0)
                    info["vram_free_gb"] = round(free / (1024 ** 3), 1)
                except Exception:
                    info["vram_free_gb"] = info["vram_total_gb"]

                # Driver version (NVIDIA-specific)
                try:
                    import subprocess
                    result = subprocess.run(
                        ["nvidia-smi", "--query-gpu=driver_version",
                         "--format=csv,noheader"],
                        capture_output=True, text=True, timeout=5
                    )
                    if result.returncode == 0:
                        info["driver_version"] = result.stdout.strip()
                except Exception:
                    pass

            except Exception as e:
                # GPU detected but something went wrong — fall back to CPU
                log.warning(f"GPU detected but initialization failed: {e}")
                info["gpu_available"] = False
                info["mode"] = "CPU"
        else:
            log.info("CUDA not available — CPU mode")

    except ImportError:
        log.warning("PyTorch not installed — CPU only mode")
    except Exception as e:
        log.warning(f"GPU detection error: {e} — CPU fallback")

    _gpu_info = info
    return info


def validate_gpu() -> bool:
    """Check GPU availability safely, return whether to use GPU.

    Never raises an exception — always returns a boolean.
    """
    try:
        info = get_gpu_info()
        return info["gpu_available"]
    except Exception:
        return False


def should_use_fp16() -> bool:
    """Check if FP16 (half precision) inference should be used."""
    try:
        info = get_gpu_info()
        return info["gpu_available"] and info["fp16_supported"]
    except Exception:
        return False


def should_batch_inference() -> bool:
    """Check if batch inference is feasible (enough VRAM)."""
    try:
        info = get_gpu_info()
        return info["gpu_available"] and info["batch_inference"]
    except Exception:
        return False


def get_device_mode() -> str:
    """Return 'GPU' or 'CPU' for display purposes."""
    try:
        info = get_gpu_info()
        return info.get("mode", "CPU")
    except Exception:
        return "CPU"


def get_vram_usage() -> Dict[str, float]:
    """Get current GPU VRAM usage."""
    try:
        import torch
        if torch.cuda.is_available():
            allocated = torch.cuda.memory_allocated(0) / (1024 ** 3)
            reserved = torch.cuda.memory_reserved(0) / (1024 ** 3)
            free, total = torch.cuda.mem_get_info(0)
            return {
                "allocated_gb": round(allocated, 2),
                "reserved_gb": round(reserved, 2),
                "free_gb": round(free / (1024 ** 3), 2),
                "total_gb": round(total / (1024 ** 3), 2),
                "utilization_pct": round((1 - free / total) * 100, 1),
            }
    except Exception:
        pass
    return {"allocated_gb": 0, "reserved_gb": 0, "free_gb": 0,
            "total_gb": 0, "utilization_pct": 0}


def clear_gpu_cache():
    """Clear GPU memory cache (useful after model loading)."""
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            log.debug("GPU cache cleared")
    except Exception:
        pass


def print_device_summary():
    """Print comprehensive device summary at startup."""
    info = get_gpu_info()

    log.info("=" * 55)
    log.info("  DEVICE SUMMARY")
    log.info("-" * 55)

    if info["gpu_available"]:
        log.info(f"  GPU:     {info['gpu_name']}")
        log.info(f"  VRAM:    {info['vram_total_gb']} GB "
                 f"(free: {info['vram_free_gb']} GB)")
        log.info(f"  CUDA:    {info['cuda_version']}")
        log.info(f"  Compute: {info['compute_capability']}")
        log.info(f"  Driver:  {info['driver_version']}")
        log.info(f"  FP16:    {'YES ✓' if info['fp16_supported'] else 'NO'}")
        log.info(f"  Batch:   {'YES ✓' if info['batch_inference'] else 'NO'}")
        log.info(f"  PyTorch: {info['torch_version']}")
    else:
        log.info("  GPU:     Not available")
        log.info("  Mode:    CPU fallback")
        log.info(f"  PyTorch: {info['torch_version']}")

    # CPU info
    try:
        import platform
        log.info(f"  CPU:     {platform.processor() or platform.machine()}")
        log.info(f"  OS:      {platform.system()} {platform.release()}")
        log.info(f"  Python:  {platform.python_version()}")
    except Exception:
        pass

    # RAM info
    try:
        import psutil
        ram = psutil.virtual_memory()
        log.info(f"  RAM:     {ram.total / (1024**3):.1f} GB "
                 f"(free: {ram.available / (1024**3):.1f} GB)")
    except ImportError:
        pass

    log.info("=" * 55)
