"""StepFun image generation backend.

Exposes StepFun's ``step-image-edit-2`` image model as an
:class:`ImageGenProvider` implementation for text-to-image and image editing.
StepFun's API returns either temporary URLs or base64 payloads; Hermes caches
both locally so gateway delivery does not depend on expiring provider URLs.
"""

from __future__ import annotations

import base64
import io
import logging
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import requests

from agent.image_gen_provider import (
    DEFAULT_ASPECT_RATIO,
    ImageGenProvider,
    error_response,
    normalize_reference_images,
    resolve_aspect_ratio,
    save_b64_image,
    save_url_image,
    success_response,
)

logger = logging.getLogger(__name__)

DEFAULT_BASE_URL = "https://api.stepfun.ai/v1"
DEFAULT_MODEL = "step-image-edit-2"
DEFAULT_RESPONSE_FORMAT = "url"
DEFAULT_STEPS = 8
DEFAULT_CFG_SCALE = 1.0

_MODELS: Dict[str, Dict[str, Any]] = {
    DEFAULT_MODEL: {
        "display": "Step Image Edit 2",
        "speed": "~10-30s",
        "strengths": "StepFun text-to-image and image editing; strong text rendering with text_mode.",
    },
}

# StepFun docs use height x width, not width x height.
_SIZES: Dict[str, str] = {
    "square": "1024x1024",
    "landscape": "768x1360",
    "portrait": "1360x768",
}


def _get_env_value(name: str) -> str:
    try:
        from hermes_cli.config import get_env_value

        value = get_env_value(name)
    except Exception:
        value = None
    return str(value or os.environ.get(name, "") or "").strip()


def _load_stepfun_config() -> Dict[str, Any]:
    try:
        from hermes_cli.config import load_config

        cfg = load_config()
        image_cfg = cfg.get("image_gen") if isinstance(cfg, dict) else None
        stepfun_cfg = image_cfg.get("stepfun") if isinstance(image_cfg, dict) else None
        return stepfun_cfg if isinstance(stepfun_cfg, dict) else {}
    except Exception as exc:
        logger.debug("Could not load image_gen.stepfun config: %s", exc)
        return {}


def _resolve_model() -> Tuple[str, Dict[str, Any]]:
    env_override = _get_env_value("STEPFUN_IMAGE_MODEL")
    if env_override in _MODELS:
        return env_override, _MODELS[env_override]

    cfg = _load_stepfun_config()
    candidate = cfg.get("model") if isinstance(cfg.get("model"), str) else None
    if candidate in _MODELS:
        return candidate, _MODELS[candidate]

    return DEFAULT_MODEL, _MODELS[DEFAULT_MODEL]


def _resolve_base_url() -> str:
    cfg = _load_stepfun_config()
    configured = str(cfg.get("base_url") or "").strip()
    return (
        configured
        or _get_env_value("STEPFUN_IMAGE_BASE_URL")
        or DEFAULT_BASE_URL
    ).rstrip("/")


def _resolve_api_key() -> str:
    return _get_env_value("STEPFUN_API_KEY") or _get_env_value("STEP_API_KEY")


def _config_bool(value: Any, default: bool = False) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"1", "true", "yes", "on", "enabled"}:
            return True
        if normalized in {"0", "false", "no", "off", "disabled"}:
            return False
    return default


def _optional_request_knobs(cfg: Dict[str, Any]) -> Dict[str, Any]:
    payload: Dict[str, Any] = {}
    for key in ("seed", "steps", "cfg_scale", "negative_prompt"):
        if key in cfg and cfg[key] not in (None, ""):
            payload[key] = cfg[key]
    payload.setdefault("steps", DEFAULT_STEPS)
    payload.setdefault("cfg_scale", DEFAULT_CFG_SCALE)
    if _config_bool(cfg.get("text_mode"), False):
        payload["text_mode"] = True
    return payload


def _source_image_file(source: str) -> Tuple[io.BytesIO, str]:
    """Return a named file-like object suitable for StepFun multipart edits."""
    source = source.strip()
    lower = source.lower()
    if lower.startswith("data:"):
        header, _, b64 = source.partition(",")
        if not b64:
            raise ValueError("data URL did not contain base64 image payload")
        data = base64.b64decode(b64)
        ext = "png"
        if "/jpeg" in header or "/jpg" in header:
            ext = "jpg"
        elif "/webp" in header:
            ext = "webp"
        bio = io.BytesIO(data)
        bio.name = f"source.{ext}"
        return bio, bio.name
    if lower.startswith(("http://", "https://")):
        response = requests.get(source, timeout=60)
        response.raise_for_status()
        suffix = Path(source.split("?", 1)[0]).suffix or ".png"
        bio = io.BytesIO(response.content)
        bio.name = f"source{suffix}"
        return bio, bio.name

    path = Path(source).expanduser()
    data = path.read_bytes()
    bio = io.BytesIO(data)
    bio.name = str(path)
    return bio, bio.name


class StepFunImageGenProvider(ImageGenProvider):
    """StepFun ``images.generations`` / ``images.edits`` backend."""

    @property
    def name(self) -> str:
        return "stepfun"

    @property
    def display_name(self) -> str:
        return "StepFun"

    def is_available(self) -> bool:
        return bool(_resolve_api_key())

    def list_models(self) -> List[Dict[str, Any]]:
        return [
            {
                "id": model_id,
                "display": meta.get("display", model_id),
                "speed": meta.get("speed", ""),
                "strengths": meta.get("strengths", ""),
                "price": "varies",
            }
            for model_id, meta in _MODELS.items()
        ]

    def default_model(self) -> Optional[str]:
        return DEFAULT_MODEL

    def get_setup_schema(self) -> Dict[str, Any]:
        return {
            "name": "StepFun",
            "badge": "paid",
            "tag": "step-image-edit-2 — text-to-image and image editing",
            "env_vars": [
                {
                    "key": "STEPFUN_API_KEY",
                    "prompt": "StepFun API key",
                    "url": "https://platform.stepfun.ai/",
                },
            ],
        }

    def capabilities(self) -> Dict[str, Any]:
        return {"modalities": ["text", "image"], "max_reference_images": 1}

    def generate(
        self,
        prompt: str,
        aspect_ratio: str = DEFAULT_ASPECT_RATIO,
        *,
        image_url: Optional[str] = None,
        reference_image_urls: Optional[List[str]] = None,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        prompt = (prompt or "").strip()
        aspect = resolve_aspect_ratio(aspect_ratio)
        if not prompt:
            return error_response(
                error="Prompt is required and must be a non-empty string",
                error_type="invalid_argument",
                provider="stepfun",
                aspect_ratio=aspect,
            )

        api_key = _resolve_api_key()
        if not api_key:
            return error_response(
                error="STEPFUN_API_KEY not set. Configure StepFun in `hermes tools` or set it in .env.",
                error_type="auth_required",
                provider="stepfun",
                aspect_ratio=aspect,
            )

        model_id, _meta = _resolve_model()
        cfg = _load_stepfun_config()
        size = _SIZES.get(aspect, _SIZES["square"])
        base_url = _resolve_base_url()
        response_format = str(cfg.get("response_format") or DEFAULT_RESPONSE_FORMAT).strip().lower()
        if response_format not in {"url", "b64_json"}:
            response_format = DEFAULT_RESPONSE_FORMAT

        sources: List[str] = []
        if isinstance(image_url, str) and image_url.strip():
            sources.append(image_url.strip())
        refs = normalize_reference_images(reference_image_urls)
        if refs:
            sources.extend(refs)
        source_image = sources[0] if sources else None
        is_edit = bool(source_image)
        modality = "image" if is_edit else "text"

        headers = {"Authorization": f"Bearer {api_key}"}
        knobs = _optional_request_knobs(cfg)

        try:
            if is_edit:
                image_file, _name = _source_image_file(source_image or "")
                with image_file:
                    data: Dict[str, Any] = {
                        "model": model_id,
                        "prompt": prompt,
                        "size": size,
                        "response_format": response_format,
                        **knobs,
                    }
                    response = requests.post(
                        f"{base_url}/images/edits",
                        headers=headers,
                        data=data,
                        files={"image": image_file},
                        timeout=180,
                    )
            else:
                payload: Dict[str, Any] = {
                    "model": model_id,
                    "prompt": prompt,
                    "size": size,
                    "response_format": response_format,
                    **knobs,
                }
                response = requests.post(
                    f"{base_url}/images/generations",
                    headers={**headers, "Content-Type": "application/json"},
                    json=payload,
                    timeout=180,
                )
            response.raise_for_status()
            result = response.json()
        except requests.HTTPError as exc:
            resp = exc.response
            status = resp.status_code if resp is not None else 0
            try:
                err_msg = resp.json().get("error", {}).get("message", resp.text[:300]) if resp is not None else str(exc)
            except Exception:
                err_msg = resp.text[:300] if resp is not None else str(exc)
            return error_response(
                error=f"StepFun image generation failed ({status}): {err_msg}",
                error_type="api_error",
                provider="stepfun",
                model=model_id,
                prompt=prompt,
                aspect_ratio=aspect,
            )
        except requests.Timeout:
            return error_response(
                error="StepFun image generation timed out (180s)",
                error_type="timeout",
                provider="stepfun",
                model=model_id,
                prompt=prompt,
                aspect_ratio=aspect,
            )
        except Exception as exc:  # noqa: BLE001
            return error_response(
                error=f"StepFun image generation failed: {exc}",
                error_type="provider_error",
                provider="stepfun",
                model=model_id,
                prompt=prompt,
                aspect_ratio=aspect,
            )

        raw_items = result.get("data") if isinstance(result, dict) else None
        image_items = raw_items if isinstance(raw_items, list) else []
        if not image_items:
            return error_response(
                error="StepFun returned no image data",
                error_type="empty_response",
                provider="stepfun",
                model=model_id,
                prompt=prompt,
                aspect_ratio=aspect,
            )
        first_raw = image_items[0]
        first = first_raw if isinstance(first_raw, dict) else {}
        b64 = first.get("b64_json")
        url = first.get("url")
        finish_reason = first.get("finish_reason")

        if b64:
            try:
                saved_path = save_b64_image(b64, prefix=f"stepfun_{model_id}")
            except Exception as exc:
                return error_response(
                    error=f"Could not save StepFun image to cache: {exc}",
                    error_type="io_error",
                    provider="stepfun",
                    model=model_id,
                    prompt=prompt,
                    aspect_ratio=aspect,
                )
            image_ref = str(saved_path)
        elif url:
            try:
                saved_path = save_url_image(url, prefix=f"stepfun_{model_id}")
            except Exception as exc:
                logger.warning(
                    "StepFun image URL %s could not be cached (%s); falling back to bare URL.",
                    url,
                    exc,
                )
                image_ref = url
            else:
                image_ref = str(saved_path)
        else:
            return error_response(
                error="StepFun response contained neither b64_json nor URL",
                error_type="empty_response",
                provider="stepfun",
                model=model_id,
                prompt=prompt,
                aspect_ratio=aspect,
            )

        extra: Dict[str, Any] = {"size": size}
        if first.get("seed") is not None:
            extra["seed"] = first.get("seed")
        if finish_reason:
            extra["finish_reason"] = finish_reason
        return success_response(
            image=image_ref,
            model=model_id,
            prompt=prompt,
            aspect_ratio=aspect,
            provider="stepfun",
            modality=modality,
            extra=extra,
        )


def register(ctx: Any) -> None:
    """Plugin entry point."""
    ctx.register_image_gen_provider(StepFunImageGenProvider())
