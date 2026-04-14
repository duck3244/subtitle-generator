"""GPU memory management: monitoring, model registry, and emergency unload."""

import gc
import logging
import time
from typing import Any

import psutil
import torch

logger = logging.getLogger(__name__)

# Unload priority (lowest priority unloaded first)
UNLOAD_PRIORITY = {
    "translator": 1,
    "diarizer": 2,
    "transcriber": 3,
}


class GPUManager:
    """Manage GPU memory across multiple models for subtitle generation pipeline."""

    def __init__(self, max_vram_usage: float = 0.85):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.max_vram_usage = max_vram_usage
        self._registry: dict[str, dict] = {}
        self._log_system_info()

    def _log_system_info(self):
        cpu_count = psutil.cpu_count()
        ram_gb = psutil.virtual_memory().total / (1024 ** 3)
        logger.info(f"CPU: {cpu_count} cores, RAM: {ram_gb:.1f}GB")

        if self.device == "cuda":
            gpu_name = torch.cuda.get_device_name()
            total_vram = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
            logger.info(f"GPU: {gpu_name}, VRAM: {total_vram:.1f}GB")
        else:
            logger.warning("No CUDA GPU available. Running on CPU.")

    def register_model(self, name: str, model: Any, estimated_vram_mb: int):
        """Register a loaded model in the registry."""
        self._registry[name] = {
            "model": model,
            "estimated_vram_mb": estimated_vram_mb,
            "loaded_at": time.time(),
        }
        logger.info(f"Registered model '{name}' (~{estimated_vram_mb}MB)")

    def unload_model(self, name: str) -> bool:
        """Unload a model and free its GPU memory."""
        if name not in self._registry:
            return False

        entry = self._registry.pop(name)
        model = entry["model"]

        if hasattr(model, "release"):
            model.release()
        elif hasattr(model, "model"):
            del model.model
        del model

        self.clear_memory()
        logger.info(f"Unloaded model '{name}'")
        return True

    def check_can_load(self, required_mb: int) -> bool:
        """Check if there is enough VRAM to load a model."""
        if self.device != "cuda":
            return True
        status = self.get_vram_status()
        available_mb = (status["total_gb"] - status["allocated_gb"]) * 1024
        return available_mb >= required_mb

    def ensure_memory(self, required_mb: int) -> bool:
        """Ensure enough VRAM is available, unloading models if necessary.

        Returns True when ``required_mb`` can be allocated after eviction,
        False otherwise. Callers MUST check the return value and surface an
        OOM error instead of attempting the load — a silent False would
        leave the registry emptied of its victims while the new model still
        fails to load, corrupting subsequent size estimates.
        """
        if self.device != "cuda":
            return True

        if self.check_can_load(required_mb):
            return True

        sorted_models = sorted(
            self._registry.keys(),
            key=lambda n: UNLOAD_PRIORITY.get(n, 0),
        )

        for name in sorted_models:
            logger.warning(f"Unloading '{name}' to free VRAM for new model")
            self.unload_model(name)
            if self.check_can_load(required_mb):
                return True

        return self.check_can_load(required_mb)

    def emergency_unload(self):
        """Unload lowest-priority models until VRAM usage drops below threshold."""
        if self.device != "cuda":
            return

        status = self.get_vram_status()
        if status["usage_ratio"] < self.max_vram_usage:
            return

        sorted_models = sorted(
            self._registry.keys(),
            key=lambda n: UNLOAD_PRIORITY.get(n, 0),
        )

        for name in sorted_models:
            logger.warning(
                f"Emergency unloading '{name}' (VRAM {status['usage_ratio']:.0%})"
            )
            self.unload_model(name)
            status = self.get_vram_status()
            if status["usage_ratio"] < self.max_vram_usage:
                break

    def clear_memory(self):
        """Run garbage collection and clear CUDA cache."""
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.synchronize()

    def get_vram_status(self) -> dict:
        """Return current VRAM usage statistics."""
        if self.device != "cuda":
            return {"device": "cpu", "allocated_gb": 0, "total_gb": 0, "usage_ratio": 0}

        allocated = torch.cuda.memory_allocated(0) / (1024 ** 3)
        reserved = torch.cuda.memory_reserved(0) / (1024 ** 3)
        total = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)

        return {
            "device": torch.cuda.get_device_name(),
            "allocated_gb": round(allocated, 2),
            "reserved_gb": round(reserved, 2),
            "total_gb": round(total, 2),
            "usage_ratio": round(allocated / total, 3) if total > 0 else 0,
            "loaded_models": list(self._registry.keys()),
        }

    def print_status(self):
        """Print human-readable VRAM status."""
        status = self.get_vram_status()
        if self.device == "cuda":
            print(f"GPU: {status['device']}")
            print(f"VRAM: {status['allocated_gb']:.1f}GB / {status['total_gb']:.1f}GB "
                  f"({status['usage_ratio']:.0%})")
            print(f"Models loaded: {', '.join(status['loaded_models']) or 'none'}")
        else:
            print("Running on CPU (no GPU)")

        ram = psutil.virtual_memory()
        print(f"RAM: {ram.used / (1024 ** 3):.1f}GB / {ram.total / (1024 ** 3):.1f}GB "
              f"({ram.percent:.0f}%)")
