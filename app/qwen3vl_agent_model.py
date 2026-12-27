from __future__ import annotations

import gc
import hashlib
import json
import os
import threading
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any

from .model_settings import (
    load_model_settings,
    normalize_model_settings,
    save_model_settings,
)

_MODEL: "Qwen3VLAgentModel | None" = None
_MODEL_LOCK = threading.Lock()


class Qwen3VLAgentModel:
    """One local multimodal model shared by general chat and contract sub-agents."""

    def __init__(self) -> None:
        settings = load_model_settings()
        self._apply_settings(settings)
        self._processor: Any = None
        self._model: Any = None
        self._load_lock = threading.Lock()
        self._infer_lock = threading.Lock()
        self._load_seconds: float | None = None
        self._last_error: str | None = None
        self._cache: OrderedDict[str, str] = OrderedDict()
        self._cache_lock = threading.Lock()
        self._cache_size = max(1, int(os.getenv("LINKCRUX_MODEL_CACHE_SIZE", "64")))
        self._cache_hits = 0
        self._cache_misses = 0

    def _apply_settings(self, settings: dict[str, Any]) -> None:
        self._model_id = str(settings["model_id"])
        self._model_path = Path(str(settings["model_path"]))
        self._load_4bit = bool(settings["load_4bit"])

    def _settings(self) -> dict[str, Any]:
        return {
            "model_id": self._model_id,
            "model_path": str(self._model_path),
            "load_4bit": self._load_4bit,
        }

    @property
    def model_path(self) -> Path:
        return self._model_path

    def _clear_loaded_memory(self) -> None:
        self._processor = None
        self._model = None
        with self._cache_lock:
            self._cache.clear()
            self._cache_hits = 0
            self._cache_misses = 0
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.ipc_collect()
        except Exception:
            pass

    def status(self) -> dict[str, Any]:
        peak_gpu_mb = None
        allocated_gpu_mb = None
        if self._model is not None:
            try:
                import torch

                peak_gpu_mb = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 2)
                allocated_gpu_mb = round(torch.cuda.memory_allocated() / (1024 * 1024), 2)
            except Exception:
                pass
        return {
            "loaded": self._model is not None,
            "model_id": self._model_id,
            "model_path": str(self._model_path),
            "model_path_exists": self._model_path.is_dir(),
            "config_exists": (self._model_path / "config.json").is_file(),
            "load_4bit": self._load_4bit,
            "load_seconds": self._load_seconds,
            "peak_gpu_mb": peak_gpu_mb,
            "allocated_gpu_mb": allocated_gpu_mb,
            "last_error": self._last_error,
            "cache_entries": len(self._cache),
            "cache_hits": self._cache_hits,
            "cache_misses": self._cache_misses,
            "cache_size": self._cache_size,
        }

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        if self._last_error and os.getenv("LINKCRUX_MODEL_RETRY_FAILED_LOAD", "0") != "1":
            raise RuntimeError(f"model load previously failed: {self._last_error}")
        with self._load_lock:
            if self._model is not None:
                return
            if self._last_error and os.getenv("LINKCRUX_MODEL_RETRY_FAILED_LOAD", "0") != "1":
                raise RuntimeError(f"model load previously failed: {self._last_error}")
            if not self._model_path.is_dir():
                self._last_error = f"FileNotFoundError: {self._model_path}"
                raise FileNotFoundError(f"Agent model directory not found: {self._model_path}")
            if not (self._model_path / "config.json").is_file():
                self._last_error = f"ValueError: config.json missing in {self._model_path}"
                raise ValueError(f"Model config.json not found: {self._model_path}")
            os.environ.setdefault("HF_HUB_OFFLINE", "1")
            os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
            import torch
            from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig

            started = time.perf_counter()
            try:
                kwargs: dict[str, Any] = {
                    "local_files_only": True,
                    "dtype": torch.bfloat16,
                    "device_map": "auto",
                    "low_cpu_mem_usage": True,
                    "use_kernels": False,
                }
                if self._load_4bit:
                    kwargs["quantization_config"] = BitsAndBytesConfig(
                        load_in_4bit=True,
                        bnb_4bit_quant_type="nf4",
                        bnb_4bit_compute_dtype=torch.bfloat16,
                        bnb_4bit_use_double_quant=True,
                    )
                self._processor = AutoProcessor.from_pretrained(
                    str(self._model_path),
                    local_files_only=True,
                )
                self._model = AutoModelForImageTextToText.from_pretrained(
                    str(self._model_path),
                    **kwargs,
                ).eval()
                self._load_seconds = round(time.perf_counter() - started, 3)
                self._last_error = None
            except Exception as exc:
                self._last_error = f"{type(exc).__name__}: {exc}"
                self._model = None
                self._processor = None
                raise

    def configure(
        self,
        *,
        model_id: str,
        model_path: str | Path,
        load_4bit: bool,
        reload: bool = True,
    ) -> dict[str, Any]:
        settings = normalize_model_settings(
            model_id=model_id,
            model_path=model_path,
            load_4bit=load_4bit,
        )
        with self._infer_lock:
            with self._load_lock:
                same = (
                    self._model_id == settings["model_id"]
                    and str(self._model_path) == settings["model_path"]
                    and self._load_4bit == settings["load_4bit"]
                )
                self._apply_settings(settings)
                if not same:
                    self._clear_loaded_memory()
                    self._load_seconds = None
                    self._last_error = None
            save_model_settings(**settings)
            if reload and (not same or self._model is None):
                try:
                    self._ensure_loaded()
                except Exception as exc:
                    self._last_error = f"{type(exc).__name__}: {exc}"
        return self.status()

    def reload(self) -> dict[str, Any]:
        with self._infer_lock:
            with self._load_lock:
                self._clear_loaded_memory()
                self._load_seconds = None
                self._last_error = None
            try:
                self._ensure_loaded()
            except Exception as exc:
                self._last_error = f"{type(exc).__name__}: {exc}"
        return self.status()

    def warmup(self) -> dict[str, Any]:
        self._ensure_loaded()
        return self.status()

    def chat(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        history: list[dict[str, Any]] | None = None,
        cache_material: dict[str, Any] | None = None,
        images: list[str | Path] | None = None,
        max_new_tokens: int = 420,
    ) -> str:
        import torch

        key_material: dict[str, Any]
        if cache_material is None:
            key_material = {
                "system": system_prompt,
                "user": user_prompt,
                "history": (history or [])[-10:],
            }
        else:
            key_material = dict(cache_material)
        key_material["model_id"] = self._model_id
        key_material["max_new_tokens"] = max_new_tokens
        if images:
            image_keys = []
            for image in images:
                if isinstance(image, (str, Path)):
                    image_path = Path(image).resolve()
                    try:
                        stat = image_path.stat()
                        image_keys.append((str(image_path), stat.st_size, stat.st_mtime_ns))
                    except OSError:
                        image_keys.append(str(image_path))
                else:
                    image_keys.append(str(image))
            key_material["images"] = image_keys
        cache_key = hashlib.sha256(
            json.dumps(key_material, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode(
                "utf-8"
            )
        ).hexdigest()

        with self._cache_lock:
            cached = self._cache.get(cache_key)
            if cached is not None:
                self._cache.move_to_end(cache_key)
                self._cache_hits += 1
                return cached
            self._cache_misses += 1

        self._ensure_loaded()
        messages: list[dict[str, Any]] = [{"role": "system", "content": system_prompt}]
        for item in (history or [])[-10:]:
            if not isinstance(item, dict):
                continue
            role = str(item.get("role") or "")
            content = str(item.get("content") or "").strip()
            if role in {"user", "assistant"} and content:
                messages.append({"role": role, "content": content[:2000]})
        if images:
            content: list[dict[str, Any]] = [
                {"type": "image", "image": str(Path(image).resolve()) if isinstance(image, (str, Path)) else image}
                for image in images
            ]
            content.append({"type": "text", "text": user_prompt})
            messages.append({"role": "user", "content": content})
        else:
            messages.append({"role": "user", "content": user_prompt})

        with self._infer_lock:
            with self._cache_lock:
                cached = self._cache.get(cache_key)
                if cached is not None:
                    self._cache.move_to_end(cache_key)
                    self._cache_hits += 1
                    return cached
            with torch.inference_mode():
                inputs = self._processor.apply_chat_template(
                    messages,
                    tokenize=True,
                    add_generation_prompt=True,
                    return_dict=True,
                    return_tensors="pt",
                )
                inputs = {
                    key: value.to(self._model.device) if hasattr(value, "to") else value
                    for key, value in inputs.items()
                }
                prompt_tokens = int(inputs["input_ids"].shape[1])
                generated = self._model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    repetition_penalty=1.03,
                )
                text = self._processor.batch_decode(
                    generated[:, prompt_tokens:],
                    skip_special_tokens=True,
                    clean_up_tokenization_spaces=False,
                )[0].strip()
        with self._cache_lock:
            self._cache[cache_key] = text
            self._cache.move_to_end(cache_key)
            while len(self._cache) > self._cache_size:
                self._cache.popitem(last=False)
        return text


def get_agent_model() -> Qwen3VLAgentModel:
    global _MODEL
    if _MODEL is None:
        with _MODEL_LOCK:
            if _MODEL is None:
                _MODEL = Qwen3VLAgentModel()
    return _MODEL
