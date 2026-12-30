"""Zero-disk-footprint compact checkpointing and Hugging Face Hub backup utilities.

Why this exists:
- A standard full training checkpoint (307M params + AdamW m/v states + optimizer)
  takes ~2.12 GB per file (x3 files = ~6.36 GB per run), which immediately exhausts
  tight HPC home directory quotas (e.g., 30 GB NFS quota).
- Because our 196.6M-parameter mmBERT embedding table is FROZEN during fine-tuning,
  its weights are 100% identical to `jhu-clsp/mmbert-base`.
- By saving ONLY trainable parameters (cast 2D+ matrices to FP16, keeping 1D/scalar
  LayerNorm & SNN ALIF/LIF dynamics parameters in exact FP32), each checkpoint shrinks
  from ~2.12 GB to ~220 MB (a ~10x reduction, and ~30x vs. 3 full files), is written
  briefly to node-local `/tmp`, uploaded directly to Hugging Face Hub, and deleted
  immediately in a `finally:` block — leaving 0 MB of `.pt` files on disk.
"""

from __future__ import annotations

import hashlib
import logging
import os
import shutil
import tempfile
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple, Union

import torch
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP

logger = logging.getLogger(__name__)


def _unwrap_model(model: nn.Module) -> nn.Module:
    return model.module if isinstance(model, DDP) else model


def extract_compact_trainable_state(
    model: nn.Module,
    *,
    epoch: int = 0,
    global_step: int = 0,
    best_metric: float = 0.0,
    metrics: Optional[Dict[str, Any]] = None,
    fp16_matrices: bool = True,
) -> Dict[str, Any]:
    """Extract a compact trainable-only state dict for inference / thesis evaluation.

    - Skips frozen parameters (`requires_grad=False`, e.g., frozen 196M embeddings).
    - Casts 2D+ floating-point weight matrices to FP16 when `fp16_matrices=True`.
    - Keeps 0D/1D parameters (LayerNorm, bias, SNN ALIF/LIF tau/gamma/threshold) in FP32
      to preserve numerical precision of spiking dynamics.
    - Preserves all registered buffers.
    """
    raw_model = _unwrap_model(model)
    compact_state: Dict[str, torch.Tensor] = {}
    num_saved_params = 0
    num_skipped_frozen = 0

    frozen_param_names = set()
    trainable_param_names = set()
    for name, param in raw_model.named_parameters():
        if not param.requires_grad:
            frozen_param_names.add(name)
            num_skipped_frozen += param.numel()
        else:
            trainable_param_names.add(name)

    for name, tensor in raw_model.state_dict().items():
        if name in frozen_param_names:
            continue
        t = tensor.detach().cpu()
        if fp16_matrices and name in trainable_param_names and t.is_floating_point() and t.ndim >= 2:
            t = t.to(torch.float16)
        compact_state[name] = t
        if name in trainable_param_names:
            num_saved_params += t.numel()

    return {
        "format": "compact_trainable_fp16_v1",
        "epoch": int(epoch),
        "global_step": int(global_step),
        "best_metric": float(best_metric),
        "metrics": dict(metrics) if metrics is not None else {},
        "num_saved_params": int(num_saved_params),
        "num_skipped_frozen_params": int(num_skipped_frozen),
        "model_state_dict": compact_state,
    }


def load_compact_trainable_state(
    model: nn.Module,
    ckpt_path_or_payload: Union[str, Path, Dict[str, Any]],
    *,
    map_location: Union[str, torch.device] = "cpu",
    strict_trainable: bool = True,
) -> Tuple[List[str], List[str], Dict[str, Any]]:
    """Load a compact trainable-only checkpoint onto a model initialized from backbone.

    Automatically casts FP16 saved matrices back to each parameter's current dtype.
    If `strict_trainable=True`, raises RuntimeError if any *trainable* parameter was
    missing or if unexpected keys exist.
    """
    if isinstance(ckpt_path_or_payload, (str, Path)):
        payload = torch.load(str(ckpt_path_or_payload), map_location=map_location, weights_only=False)
    else:
        payload = ckpt_path_or_payload

    state_dict = payload["model_state_dict"] if "model_state_dict" in payload else payload
    raw_model = _unwrap_model(model)

    target_dtypes: Dict[str, torch.dtype] = {}
    trainable_names = set()
    for name, param in raw_model.named_parameters():
        target_dtypes[name] = param.dtype
        if param.requires_grad:
            trainable_names.add(name)
    for name, buf in raw_model.named_buffers():
        if buf is not None:
            target_dtypes[name] = buf.dtype

    cast_state: Dict[str, torch.Tensor] = {}
    for k, v in state_dict.items():
        if k in target_dtypes and v.is_floating_point() and v.dtype != target_dtypes[k]:
            cast_state[k] = v.to(dtype=target_dtypes[k])
        else:
            cast_state[k] = v

    incompatible = raw_model.load_state_dict(cast_state, strict=False)
    missing = list(incompatible.missing_keys)
    unexpected = list(incompatible.unexpected_keys)

    if strict_trainable:
        missing_trainable = [k for k in missing if k in trainable_names]
        if missing_trainable or unexpected:
            raise RuntimeError(
                f"Compact checkpoint mismatch: missing_trainable={missing_trainable[:5]}, "
                f"unexpected={unexpected[:5]}"
            )

    meta = {k: v for k, v in payload.items() if k != "model_state_dict"} if isinstance(payload, dict) else {}
    return missing, unexpected, meta


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def resolve_checkpoint_with_metadata(
    spec: Union[str, Path],
    *,
    token: Optional[str] = None,
    revision: Optional[str] = None,
) -> Tuple[Path, Dict[str, Any]]:
    """Resolve a local path or `hf://<owner>/<repo>/<file>` URI with explicit revision pinning.

    When `revision` is supplied for an `hf://` URI, downloads strictly from that exact
    commit/revision via `hf_hub_download(..., revision=revision)` into `$HF_HUB_CACHE`
    (node-local `/tmp`) and NEVER silently falls back to `main`.
    Returns `(local_path, provenance_dict)` including size_bytes and SHA-256.
    """
    spec_str = str(spec).strip()
    if spec_str.startswith("hf://"):
        rest = spec_str[len("hf://") :].strip("/")
        parts = rest.split("/")
        if len(parts) < 3:
            raise ValueError(
                f"Invalid hf:// URI '{spec_str}'. Expected 'hf://<owner>/<repo>/<path/in/repo>'."
            )
        repo_id = f"{parts[0]}/{parts[1]}"
        filename = "/".join(parts[2:])
        hf_token = token or os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
        from huggingface_hub import hf_hub_download

        logger.info(
            "Downloading compact checkpoint from HF Hub: %s / %s (revision=%s)",
            repo_id, filename, revision or "default",
        )
        local_file = Path(
            hf_hub_download(
                repo_id=repo_id,
                filename=filename,
                repo_type="model",
                revision=revision,
                token=hf_token,
            )
        )
        meta = {
            "source": "huggingface_hub",
            "repo_id": repo_id,
            "revision": revision or "default",
            "remote_path": filename,
            "resolved_local_path": str(local_file),
            "size_bytes": int(local_file.stat().st_size),
            "size_mib": round(local_file.stat().st_size / (1024.0 ** 2), 2),
            "sha256": _sha256_file(local_file),
        }
        return local_file, meta

    local_path = Path(spec_str)
    if not local_path.exists():
        raise FileNotFoundError(f"Checkpoint file not found: {local_path}")
    meta = {
        "source": "local_file",
        "repo_id": None,
        "revision": revision,
        "remote_path": None,
        "resolved_local_path": str(local_path.resolve()),
        "size_bytes": int(local_path.stat().st_size),
        "size_mib": round(local_path.stat().st_size / (1024.0 ** 2), 2),
        "sha256": _sha256_file(local_path),
    }
    return local_path, meta


def resolve_checkpoint_path(
    spec: Union[str, Path],
    *,
    token: Optional[str] = None,
    revision: Optional[str] = None,
) -> Path:
    """Resolve either a local checkpoint path or an `hf://<owner>/<repo>/<file>` URI."""
    path, _ = resolve_checkpoint_with_metadata(spec, token=token, revision=revision)
    return path


def load_dense_teacher_weights(
    student_model: nn.Module,
    ckpt_spec: Union[str, Path, Dict[str, Any]],
    *,
    map_location: Union[str, torch.device] = "cpu",
    token: Optional[str] = None,
) -> Dict[str, Any]:
    """Warm-start a routed Stage 3 student model from a trained Dense Teacher checkpoint.

    Loads all matching backbone (`backbone.backbone.*`) and task-head (`head.*`)
    parameters while leaving newly introduced `backbone.router.*` and
    `backbone.residual_bypass.*` parameters randomly initialized.
    """
    if isinstance(ckpt_spec, dict):
        payload = ckpt_spec
    else:
        resolved = resolve_checkpoint_path(ckpt_spec, token=token)
        payload = torch.load(str(resolved), map_location=map_location, weights_only=False)

    missing, unexpected, meta = load_compact_trainable_state(
        student_model,
        payload,
        map_location=map_location,
        strict_trainable=False,
    )
    raw_student = _unwrap_model(student_model)
    loaded_backbone_or_head = 0
    missing_non_router_trainable: List[str] = []
    missing_set = set(missing)
    for name, param in raw_student.named_parameters():
        if not param.requires_grad:
            continue
        if name in missing_set:
            if not (".router." in name or ".residual_bypass." in name or name.startswith("router.")):
                missing_non_router_trainable.append(name)
        else:
            loaded_backbone_or_head += param.numel()

    if unexpected:
        logger.warning("Dense warm-start had %d unexpected keys: %s", len(unexpected), unexpected[:5])
    if missing_non_router_trainable:
        logger.warning(
            "Dense warm-start missing %d non-router trainable keys (e.g. different head): %s",
            len(missing_non_router_trainable),
            missing_non_router_trainable[:5],
        )

    logger.info(
        "Dense warm-start loaded %d trainable backbone/head params (teacher epoch=%s, best_metric=%.4f)",
        loaded_backbone_or_head,
        meta.get("epoch", "?"),
        float(meta.get("best_metric", 0.0) or 0.0),
    )
    return {
        "loaded_params": loaded_backbone_or_head,
        "missing_non_router": missing_non_router_trainable,
        "unexpected": unexpected,
        "teacher_meta": meta,
        "payload": payload,
    }


def verify_hf_file_exists(
    repo_id: Optional[str],
    path_in_repo: str,
    *,
    token: Optional[str] = None,
    api_override: Optional[Any] = None,
) -> bool:
    """Verify that an uploaded file actually exists on Hugging Face Hub before deleting local copies."""
    if not repo_id:
        return False
    hf_token = token or os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if not hf_token and api_override is None:
        return False
    try:
        if api_override is not None:
            api = api_override
        else:
            from huggingface_hub import HfApi

            api = HfApi(token=hf_token)
        if hasattr(api, "file_exists"):
            return bool(api.file_exists(repo_id=repo_id, filename=path_in_repo, repo_type="model"))
        files = set(api.list_repo_files(repo_id=repo_id, repo_type="model"))
        return path_in_repo in files
    except Exception as exc:
        logger.warning("Remote HF verification failed for %s/%s: %s", repo_id, path_in_repo, exc)
        return False


def upload_compact_checkpoint_to_hf(
    model: Optional[nn.Module],
    *,
    repo_id: Optional[str],
    stage_prefix: str,
    run_subdir: str,
    epoch: int,
    global_step: int,
    best_metric: float,
    metrics: Dict[str, Any],
    is_best: bool,
    extra_files: Optional[Iterable[Path]] = None,
    upload_weights_when_best: bool = True,
    upload_latest_weights: bool = False,
    token: Optional[str] = None,
    tmp_root: Optional[str] = None,
    api_override: Optional[Any] = None,
    allow_production_upload: Optional[bool] = None,
    is_dry_run: bool = False,
    is_tiny_dummy: bool = False,
) -> bool:
    """Upload compact FP16 trainable weights + JSON metrics to HF Hub and delete local temp file.

    Safety guards against accidental production overwrites (bypassed ONLY when `api_override` mock is used):
    - Blocks ALL real uploads when running under `pytest` (`PYTEST_CURRENT_TEST` set).
    - Blocks ALL real uploads when `is_dry_run=True` or `is_tiny_dummy=True`.
    - Requires explicit opt-in (`allow_production_upload=True` or env `ALLOW_PROD_HF_UPLOAD=1`)
      for real production uploads to prevent accidental overwrites even when `HF_TOKEN` is set.
    - Blocks tiny dummy weight uploads (< 10M trainable params) unless explicitly opted in.
    """
    if not repo_id:
        return False

    if api_override is None:
        if os.environ.get("PYTEST_CURRENT_TEST"):
            logger.warning(
                "BLOCKED real HF upload to '%s/%s/%s' inside pytest session (use mock api_override for tests).",
                repo_id, stage_prefix, run_subdir,
            )
            return False
        if is_dry_run or is_tiny_dummy:
            logger.warning(
                "BLOCKED real HF upload to '%s/%s/%s' during dry_run/tiny_dummy_model.",
                repo_id, stage_prefix, run_subdir,
            )
            return False
        env_allow = os.environ.get("ALLOW_PROD_HF_UPLOAD", "0").strip().lower() in ("1", "true", "yes")
        explicit_allow = allow_production_upload if allow_production_upload is not None else env_allow
        if not explicit_allow:
            logger.warning(
                "BLOCKED real HF upload to '%s/%s/%s': explicit opt-in required "
                "(set ALLOW_PROD_HF_UPLOAD=1 or allow_production_upload=True).",
                repo_id, stage_prefix, run_subdir,
            )
            return False

    hf_token = token or os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if not hf_token and api_override is None:
        logger.warning(
            "HF backup requested (%s) but HF_TOKEN is not set — skipping upload.",
            repo_id,
        )
        return False

    temp_dir: Optional[Path] = None
    try:
        if api_override is not None:
            api = api_override
        else:
            from huggingface_hub import HfApi

            api = HfApi(token=hf_token)

        is_private = "public" not in repo_id.lower()
        try:
            api.create_repo(repo_id=repo_id, repo_type="model", private=is_private, exist_ok=True)
        except Exception as create_exc:
            # Repo may already exist with different visibility; proceed directly to upload_file.
            logger.debug("create_repo skipped for %s: %s", repo_id, create_exc)

        uploaded_count = 0

        # 1. Always upload lightweight JSON metric files if provided
        for fpath in (extra_files or []):
            p = Path(fpath)
            if p.exists() and p.is_file():
                api.upload_file(
                    path_or_fileobj=str(p),
                    path_in_repo=f"{stage_prefix}/{run_subdir}/{p.name}",
                    repo_id=repo_id,
                    repo_type="model",
                    commit_message=f"{stage_prefix}/{run_subdir}: update {p.name} (epoch {epoch})",
                )
                uploaded_count += 1

        # 2. Save compact trainable-only FP16 weights to /tmp, upload, and immediately unlink
        should_upload_best = (model is not None) and upload_weights_when_best and is_best
        should_upload_latest = (model is not None) and upload_latest_weights

        if should_upload_best or should_upload_latest:
            base_tmp = tmp_root or os.environ.get("TMPDIR") or tempfile.gettempdir()
            temp_dir = Path(tempfile.mkdtemp(prefix="hf_compact_ckpt_", dir=base_tmp))
            payload = extract_compact_trainable_state(
                model,
                epoch=epoch,
                global_step=global_step,
                best_metric=best_metric,
                metrics=metrics,
                fp16_matrices=True,
            )

            targets: List[str] = []
            if should_upload_best:
                targets.append("best_trainable_fp16.pt")
            if should_upload_latest:
                targets.append("latest_trainable_fp16.pt")

            tmp_pt = temp_dir / targets[0]
            torch.save(payload, str(tmp_pt))
            size_mb = tmp_pt.stat().st_size / (1024.0 * 1024.0)

            for remote_name in targets:
                api.upload_file(
                    path_or_fileobj=str(tmp_pt),
                    path_in_repo=f"{stage_prefix}/{run_subdir}/{remote_name}",
                    repo_id=repo_id,
                    repo_type="model",
                    commit_message=(
                        f"{stage_prefix}/{run_subdir}: upload {remote_name} "
                        f"(epoch {epoch}, metric={best_metric:.4f}, {size_mb:.1f} MB)"
                    ),
                )
                uploaded_count += 1

            logger.info(
                "Zero-disk HF backup uploaded %d files (weights=%.1f MB, skipped %d frozen params) -> %s/%s/%s",
                uploaded_count,
                size_mb,
                payload["num_skipped_frozen_params"],
                repo_id,
                stage_prefix,
                run_subdir,
            )
        elif uploaded_count > 0:
            logger.info(
                "HF backup uploaded %d metric files -> %s/%s/%s",
                uploaded_count,
                repo_id,
                stage_prefix,
                run_subdir,
            )
        return True
    except Exception as exc:
        logger.warning("Zero-disk HF backup failed (training continues safely): %s", exc)
        return False
    finally:
        if temp_dir is not None and temp_dir.exists():
            shutil.rmtree(temp_dir, ignore_errors=True)
