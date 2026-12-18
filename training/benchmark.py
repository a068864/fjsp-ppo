"""Multi-phase hardware & PPO throughput benchmark (ROCm / CUDA / MPS / CPU)."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import platform
import re
import subprocess
import sys
import threading
import time
from typing import Any, Dict, List, Optional

import torch

from config import TrainConfig
from envs.batched_fjsp_env import BatchedFJSPEnv
from training.make_env import make_batched_env
from training.ppo_trainer import PPOTrainer
from utils import get_device, get_logger, set_global_seed

logger = get_logger(__name__)


@dataclass
class BaselineMetrics:
    """Warmup-isolated multi-phase throughput, latency, and hardware telemetry."""

    fps: float
    rss_mb: float
    cuda_alloc_mb: float
    gpu_util_pct: Optional[float]
    n_env_steps: int
    n_envs: int
    n_machines: int
    n_jobs: int
    avg_ops: int
    device: str
    rollout_fps: float = 0.0
    train_fps: float = 0.0
    update_ms: float = 0.0
    env_only_fps: float = 0.0
    train_total_fps: float = 0.0
    ppo_update_ms: float = 0.0
    warmup_steps: int = 0
    warmup_elapsed_s: float = 0.0
    infer_k1_ms_step: float = 0.0
    infer_k1_ms_ep: float = 0.0
    infer_k16_ms_step: float = 0.0
    infer_k16_ms_ep: float = 0.0
    gpu_backend: str = "cpu"
    device_name: str = ""
    device_arch: str = ""
    amp_dtype: str = "fp32"
    sdpa_backend: str = "math"
    cuda_reserved_mb: float = 0.0
    gpu_util_max_pct: Optional[float] = None
    gpu_util_samples: int = 0

    def to_dict(self) -> Dict[str, Any]:
        """Serialize metrics to a JSON-compatible dictionary."""
        return asdict(self)

    def to_json(self, *, indent: int = 2) -> str:
        """Serialize metrics to JSON."""
        return json.dumps(self.to_dict(), indent=indent)

    def format_summary(self) -> str:
        gpu = (
            "n/a"
            if self.gpu_util_pct is None
            else f"{self.gpu_util_pct:.1f}% (peak={self.gpu_util_max_pct:.1f}%, n={self.gpu_util_samples})"
            if self.gpu_util_max_pct is not None
            else f"{self.gpu_util_pct:.1f}%"
        )
        return "\n".join(
            [
                f"Instance               : {self.n_machines}x{self.n_jobs}x{self.avg_ops}",
                f"Backend / Device       : {self.gpu_backend} / {self.device} ({self.device_name}, {self.device_arch})",
                f"AMP / SDPA             : {self.amp_dtype} / {self.sdpa_backend}",
                f"n_envs / steps / warm  : {self.n_envs} / {self.n_env_steps} / {self.warmup_steps} ({self.warmup_elapsed_s:.2f}s)",
                f"Phase A Env-Only FPS   : {self.env_only_fps:.2f}",
                f"Phase B Rollout FPS    : {self.rollout_fps:.2f}",
                f"Phase B Infer K=1      : {self.infer_k1_ms_step:.3f} ms/step ({self.infer_k1_ms_ep:.2f} ms/ep)",
                f"Phase B Infer K=16     : {self.infer_k16_ms_step:.3f} ms/step ({self.infer_k16_ms_ep:.2f} ms/ep)",
                f"Phase C Train FPS      : {self.train_total_fps:.2f} (ppo_update={self.ppo_update_ms:.1f} ms)",
                f"Memory (RSS / VRAM)    : {self.rss_mb:.1f} MB RSS | alloc={self.cuda_alloc_mb:.1f} MB | reserved={self.cuda_reserved_mb:.1f} MB",
                f"GPU util (mid-Phase C) : {gpu}",
            ]
        )


def process_rss_bytes() -> int:
    """Current process working-set / max RSS in bytes."""
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes

        class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("cb", ctypes.c_ulong),
                ("PageFaultCount", ctypes.c_ulong),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        psapi = ctypes.WinDLL("psapi", use_last_error=True)
        kernel32.GetCurrentProcess.restype = wintypes.HANDLE
        psapi.GetProcessMemoryInfo.argtypes = [
            wintypes.HANDLE,
            ctypes.POINTER(PROCESS_MEMORY_COUNTERS),
            wintypes.DWORD,
        ]
        psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
        counters = PROCESS_MEMORY_COUNTERS()
        counters.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)
        ok = psapi.GetProcessMemoryInfo(
            kernel32.GetCurrentProcess(),
            ctypes.byref(counters),
            counters.cb,
        )
        if not ok:
            raise OSError("GetProcessMemoryInfo failed")
        return int(counters.WorkingSetSize)

    import resource

    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return int(rss)
    return int(rss) * 1024


def _detect_gpu_backend(device: torch.device) -> str:
    if device.type == "cuda":
        if getattr(torch.version, "hip", None):
            return "rocm"
        return "cuda"
    if device.type == "mps":
        return "mps"
    return "cpu"


def detect_hardware_telemetry(device: torch.device) -> Dict[str, str]:
    """Detect GPU vendor backend, architecture, AMP dtype, and SDPA backends."""
    backend = _detect_gpu_backend(device)
    if device.type == "cuda" and torch.cuda.is_available():
        idx = int(device.index or 0)
        device_name = str(torch.cuda.get_device_name(idx))
        props = torch.cuda.get_device_properties(idx)
        gcn_arch = getattr(props, "gcnArchName", None)
        if gcn_arch:
            device_arch = str(gcn_arch).split(":")[0]
        else:
            device_arch = f"sm_{props.major}{props.minor}"
        amp_dtype = "bf16" if torch.cuda.is_bf16_supported() else "fp16"

        sdpa_parts: List[str] = []
        cuda_be = getattr(torch.backends, "cuda", None)
        if cuda_be is not None:
            for label, fn_name in (
                ("flash", "flash_sdp_enabled"),
                ("mem_efficient", "mem_efficient_sdp_enabled"),
                ("math", "math_sdp_enabled"),
            ):
                fn = getattr(cuda_be, fn_name, None)
                if callable(fn):
                    try:
                        if fn():
                            sdpa_parts.append(label)
                    except Exception:
                        pass
        sdpa_backend = "+".join(sdpa_parts) if sdpa_parts else "default"
    elif device.type == "mps":
        device_name = "Apple MPS"
        device_arch = platform.machine() or "mps"
        amp_dtype = "fp32"
        sdpa_backend = "math"
    else:
        device_name = platform.processor() or "CPU"
        device_arch = platform.machine() or "cpu"
        amp_dtype = "fp32"
        sdpa_backend = "math"

    return {
        "gpu_backend": backend,
        "device_name": device_name,
        "device_arch": device_arch,
        "amp_dtype": amp_dtype,
        "sdpa_backend": sdpa_backend,
    }


def _extract_first_number(obj: Any, keys: tuple[str, ...]) -> Optional[float]:
    if isinstance(obj, dict):
        for k, v in obj.items():
            if any(key in str(k).lower() for key in keys):
                if isinstance(v, (int, float)):
                    return float(v)
                if isinstance(v, dict) and "value" in v and isinstance(v["value"], (int, float)):
                    return float(v["value"])
                if isinstance(v, str):
                    m = re.search(r"([0-9]+(?:\.[0-9]+)?)", v)
                    if m:
                        return float(m.group(1))
            nested = _extract_first_number(v, keys)
            if nested is not None:
                return nested
    elif isinstance(obj, list):
        for item in obj:
            nested = _extract_first_number(item, keys)
            if nested is not None:
                return nested
    return None


def sample_gpu_util_pct(backend: str = "cuda", device_index: int = 0) -> Optional[float]:
    """Sample live GPU utilization percentage for ROCm or NVIDIA CUDA."""
    if backend == "rocm":
        for cmd in (
            ["amd-smi", "metric", "-u", "--json"],
            ["rocm-smi", "--showuse", "--json"],
        ):
            try:
                out = subprocess.check_output(cmd, stderr=subprocess.DEVNULL, text=True, timeout=1.5)
                parsed = json.loads(out)
                val = _extract_first_number(parsed, ("gfx_activity", "gpu use", "usage", "gfx"))
                if val is not None:
                    return val
            except (OSError, subprocess.SubprocessError, ValueError, json.JSONDecodeError):
                pass
        try:
            out = subprocess.check_output(
                ["rocm-smi", "--showuse"], stderr=subprocess.DEVNULL, text=True, timeout=1.5
            )
            m = re.search(r"GPU use \(%\)\s*:\s*([0-9]+(?:\.[0-9]+)?)", out)
            if m:
                return float(m.group(1))
        except (OSError, subprocess.SubprocessError, ValueError):
            pass
        return None

    if backend == "cuda":
        try:
            import pynvml  # type: ignore[import-not-found]

            pynvml.nvmlInit()
            try:
                handle = pynvml.nvmlDeviceGetHandleByIndex(int(device_index))
                util = pynvml.nvmlDeviceGetUtilizationRates(handle)
                return float(util.gpu)
            finally:
                pynvml.nvmlShutdown()
        except Exception:
            pass
        try:
            out = subprocess.check_output(
                [
                    "nvidia-smi",
                    "--query-gpu=utilization.gpu",
                    "--format=csv,noheader,nounits",
                ],
                stderr=subprocess.DEVNULL,
                text=True,
                timeout=1.5,
            )
            lines = out.strip().splitlines()
            if lines:
                idx = min(int(device_index), len(lines) - 1)
                return float(lines[idx])
        except (OSError, subprocess.SubprocessError, ValueError, IndexError):
            pass
    return None


class _GpuUtilSampler:
    """Background daemon sampler polling GPU utilization mid-workload."""

    def __init__(self, backend: str, device_index: int = 0, interval_s: float = 0.05) -> None:
        self.backend = backend
        self.device_index = int(device_index)
        self.interval_s = float(interval_s)
        self.samples: List[float] = []
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def _run(self) -> None:
        while not self._stop.is_set():
            val = sample_gpu_util_pct(self.backend, self.device_index)
            if val is not None:
                self.samples.append(float(val))
            if self._stop.wait(self.interval_s):
                break

    def start(self) -> None:
        if self.backend not in ("rocm", "cuda"):
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
            self._thread = None


def _sync_device(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        try:
            torch.mps.synchronize()
        except Exception:
            pass


def _measure_inference_k(
    policy: torch.nn.Module,
    bench_cfg: TrainConfig,
    device: torch.device,
    k: int,
    *,
    warmup: bool,
) -> tuple[float, float]:
    """Measure 1 full episode inference latency (ms/step, ms/ep) at batch size ``k``."""
    benv = BatchedFJSPEnv(
        bench_cfg.env,
        n_envs=int(k),
        seed=int(bench_cfg.seed) + 777,
        device=device,
        auto_reset=False,
        use_prefetcher=False,
        record_completed_schedules=False,
    )
    try:
        obs = benv.reset()
        if warmup:
            with torch.no_grad():
                fa, _, _, _ = policy.act(obs, deterministic=(k == 1))
                benv.step(fa)
            obs = benv.reset()

        _sync_device(device)
        t0 = time.perf_counter()
        dones = torch.zeros(int(k), dtype=torch.bool, device=device)
        steps = 0
        with torch.no_grad():
            while not bool(dones.all().item()):
                fa, _, _, _ = policy.act(obs, deterministic=(k == 1))
                obs, _, dones, _ = benv.step(fa)
                steps += 1
        _sync_device(device)
        ep_ms = (time.perf_counter() - t0) * 1000.0
        step_ms = ep_ms / float(max(steps, 1))
        return step_ms, ep_ms
    finally:
        benv.close()


def measure_training_baseline(
    cfg: TrainConfig,
    *,
    n_env_steps: int = 64,
    warmup_steps: int = 16,
) -> BaselineMetrics:
    """Run warmup-isolated 3-phase hardware & PPO throughput benchmark.

    Phases after ``warmup_steps``:
      - Phase A: Pure ``BatchedFJSPEnv.step`` throughput (``env_only_fps``)
      - Phase B: Full rollout collection (``rollout_fps``) + K=1 / K=16 inference
      - Phase C: End-to-end PPO rollout + SGD update (``train_total_fps``, ``ppo_update_ms``)
    """
    if n_env_steps <= 0:
        raise ValueError(f"n_env_steps must be positive, got {n_env_steps}")
    if warmup_steps < 0:
        raise ValueError(f"warmup_steps must be >= 0, got {warmup_steps}")

    set_global_seed(cfg.seed, deterministic=cfg.deterministic_torch)
    device = get_device(cfg.device)
    hw = detect_hardware_telemetry(device)

    bench_cfg = TrainConfig(**cfg.to_dict())
    bench_cfg.ppo.n_steps = int(n_env_steps)
    total_steps = int(n_env_steps) * int(bench_cfg.n_envs)
    if total_steps % int(bench_cfg.ppo.batch_size) != 0:
        bench_cfg.ppo.batch_size = min(int(bench_cfg.ppo.batch_size), total_steps)
        while total_steps % int(bench_cfg.ppo.batch_size) != 0 and bench_cfg.ppo.batch_size > 1:
            bench_cfg.ppo.batch_size -= 1
    bench_cfg.validate()

    env = make_batched_env(bench_cfg, n_envs=bench_cfg.n_envs, auto_reset=True, use_prefetcher=True)
    try:
        trainer = PPOTrainer(bench_cfg, env, enable_tensorboard=False)
        obs = env.reset()

        # Warmup before resetting timers or peak memory stats (compile / MIOpen / cuBLAS)
        t_warm0 = time.perf_counter()
        if warmup_steps > 0:
            with torch.no_grad():
                for _ in range(int(warmup_steps)):
                    fa, _, _, _ = trainer.policy.act(obs, deterministic=False)
                    obs, _, _, _ = env.step(fa)
            obs, _ = trainer.collect_rollouts(obs)
            trainer.ppo_update()
            trainer.num_timesteps = 0
        _sync_device(device)
        warmup_elapsed_s = float(time.perf_counter() - t_warm0)

        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
            _sync_device(device)

        # Phase A: Pure Environment Throughput
        _sync_device(device)
        t_a0 = time.perf_counter()
        with torch.no_grad():
            for _ in range(int(n_env_steps)):
                rand_scores = torch.rand(obs.action_mask.shape, device=device, dtype=torch.float32)
                masked_scores = torch.where(
                    obs.action_mask,
                    rand_scores,
                    torch.full_like(rand_scores, -1.0),
                )
                fa = masked_scores.argmax(dim=1)
                obs, _, _, _ = env.step(fa)
        _sync_device(device)
        a_elapsed = max(time.perf_counter() - t_a0, 1e-8)
        env_only_fps = float(total_steps) / a_elapsed

        # Phase B: Rollout Collection + Inference Latency (K=1 & K=16)
        _sync_device(device)
        t_b0 = time.perf_counter()
        obs, _ = trainer.collect_rollouts(obs)
        _sync_device(device)
        b_elapsed = max(time.perf_counter() - t_b0, 1e-8)
        rollout_fps = float(total_steps) / b_elapsed

        k1_step_ms, k1_ep_ms = _measure_inference_k(
            trainer.policy, bench_cfg, device, k=1, warmup=(warmup_steps > 0)
        )
        k16_step_ms, k16_ep_ms = _measure_inference_k(
            trainer.policy, bench_cfg, device, k=16, warmup=(warmup_steps > 0)
        )

        # Phase C: Full End-to-End PPO Training + Peak VRAM + Mid-Workload GPU Util
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        sampler = _GpuUtilSampler(hw["gpu_backend"], device_index=int(device.index or 0))
        sampler.start()
        _sync_device(device)
        t_c0 = time.perf_counter()
        obs, _ = trainer.collect_rollouts(obs)
        _sync_device(device)
        t_c_roll = time.perf_counter()
        trainer.ppo_update()
        _sync_device(device)
        t_c_end = time.perf_counter()
        sampler.stop()

        upd_elapsed = max(t_c_end - t_c_roll, 1e-8)
        tot_elapsed = max(t_c_end - t_c0, 1e-8)
        train_total_fps = float(total_steps) / tot_elapsed
        ppo_update_ms = upd_elapsed * 1000.0

        cuda_alloc_mb = 0.0
        cuda_reserved_mb = 0.0
        if device.type == "cuda":
            cuda_alloc_mb = float(torch.cuda.max_memory_allocated(device)) / (1024.0 * 1024.0)
            cuda_reserved_mb = float(torch.cuda.max_memory_reserved(device)) / (1024.0 * 1024.0)

        util_mean: Optional[float] = None
        util_max: Optional[float] = None
        if sampler.samples:
            util_mean = float(sum(sampler.samples) / len(sampler.samples))
            util_max = float(max(sampler.samples))
        elif device.type == "cuda":
            snap = sample_gpu_util_pct(hw["gpu_backend"], device_index=int(device.index or 0))
            if snap is not None:
                util_mean = snap
                util_max = snap

        metrics = BaselineMetrics(
            fps=rollout_fps,
            rollout_fps=rollout_fps,
            train_fps=train_total_fps,
            update_ms=ppo_update_ms,
            env_only_fps=env_only_fps,
            train_total_fps=train_total_fps,
            ppo_update_ms=ppo_update_ms,
            warmup_steps=int(warmup_steps),
            warmup_elapsed_s=warmup_elapsed_s,
            infer_k1_ms_step=k1_step_ms,
            infer_k1_ms_ep=k1_ep_ms,
            infer_k16_ms_step=k16_step_ms,
            infer_k16_ms_ep=k16_ep_ms,
            rss_mb=process_rss_bytes() / (1024.0 * 1024.0),
            cuda_alloc_mb=cuda_alloc_mb,
            cuda_reserved_mb=cuda_reserved_mb,
            gpu_util_pct=util_mean,
            gpu_util_max_pct=util_max,
            gpu_util_samples=len(sampler.samples),
            n_env_steps=int(n_env_steps),
            n_envs=int(bench_cfg.n_envs),
            n_machines=int(bench_cfg.env.n_machines),
            n_jobs=int(bench_cfg.env.n_jobs),
            avg_ops=int(bench_cfg.env.avg_operations_per_job),
            device=str(device),
            gpu_backend=hw["gpu_backend"],
            device_name=hw["device_name"],
            device_arch=hw["device_arch"],
            amp_dtype=hw["amp_dtype"],
            sdpa_backend=hw["sdpa_backend"],
        )
        logger.info("Throughput benchmark:\n%s", metrics.format_summary())
        return metrics
    finally:
        env.close()


__all__ = [
    "BaselineMetrics",
    "detect_hardware_telemetry",
    "gpu_util_pct",
    "measure_training_baseline",
    "process_rss_bytes",
    "sample_gpu_util_pct",
]
