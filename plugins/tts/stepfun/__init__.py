"""StepFun text-to-speech backend."""

from __future__ import annotations

import logging
import os
from typing import Any, Dict, List, Optional

import requests

from agent.tts_provider import TTSProvider

logger = logging.getLogger(__name__)

DEFAULT_BASE_URL = "https://api.stepfun.ai/step_plan/v1"
DEFAULT_MODEL = "stepaudio-2.5-tts"
DEFAULT_VOICE = "lively-girl"
DEFAULT_RESPONSE_FORMAT = "mp3"
DEFAULT_SAMPLE_RATE = 24000
MAX_TEXT_LENGTH = 1000

_MODELS: List[Dict[str, Any]] = [
    {
        "id": "stepaudio-2.5-tts",
        "display": "StepAudio 2.5 TTS",
        "languages": ["zh", "en"],
        "max_text_length": MAX_TEXT_LENGTH,
    },
    {
        "id": "step-tts-2",
        "display": "Step TTS 2",
        "languages": ["zh", "en"],
        "max_text_length": MAX_TEXT_LENGTH,
    },
]

_VOICES: List[Dict[str, Any]] = [
    {"id": "lively-girl", "display": "Lively Girl", "language": "multilingual"},
]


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
        tts_cfg = cfg.get("tts") if isinstance(cfg, dict) else None
        stepfun_cfg = tts_cfg.get("stepfun") if isinstance(tts_cfg, dict) else None
        return stepfun_cfg if isinstance(stepfun_cfg, dict) else {}
    except Exception as exc:
        logger.debug("Could not load tts.stepfun config: %s", exc)
        return {}


def _resolve_api_key() -> str:
    return _get_env_value("STEPFUN_API_KEY") or _get_env_value("STEP_API_KEY")


def _resolve_base_url(cfg: Dict[str, Any]) -> str:
    return (
        str(cfg.get("base_url") or "").strip()
        or _get_env_value("STEPFUN_TTS_BASE_URL")
        or _get_env_value("STEPFUN_BASE_URL")
        or DEFAULT_BASE_URL
    ).rstrip("/")


def _format_for_api(fmt: str) -> str:
    normalized = (fmt or DEFAULT_RESPONSE_FORMAT).strip().lower().lstrip(".")
    if normalized == "ogg":
        return "opus"
    if normalized in {"mp3", "wav", "flac", "opus", "pcm"}:
        return normalized
    return DEFAULT_RESPONSE_FORMAT


def _optional_payload(cfg: Dict[str, Any], model: str) -> Dict[str, Any]:
    payload: Dict[str, Any] = {}
    for key in ("volume", "sample_rate", "markdown_filter", "return_url", "stream_format"):
        if key in cfg and cfg[key] not in (None, ""):
            payload[key] = cfg[key]
    payload.setdefault("sample_rate", DEFAULT_SAMPLE_RATE)
    if model == "stepaudio-2.5-tts" and cfg.get("instruction"):
        payload["instruction"] = str(cfg["instruction"])
    if cfg.get("voice_label") is not None:
        payload["voice_label"] = cfg["voice_label"]
    if cfg.get("pronunciation_map") is not None:
        payload["pronunciation_map"] = cfg["pronunciation_map"]
    return payload


class StepFunTTSProvider(TTSProvider):
    """StepFun ``audio/speech`` TTS backend."""

    @property
    def name(self) -> str:
        return "stepfun"

    @property
    def display_name(self) -> str:
        return "StepFun"

    @property
    def voice_compatible(self) -> bool:
        return True

    def is_available(self) -> bool:
        return bool(_resolve_api_key())

    def list_voices(self) -> List[Dict[str, Any]]:
        return list(_VOICES)

    def list_models(self) -> List[Dict[str, Any]]:
        return list(_MODELS)

    def default_model(self) -> Optional[str]:
        return DEFAULT_MODEL

    def default_voice(self) -> Optional[str]:
        return DEFAULT_VOICE

    def get_setup_schema(self) -> Dict[str, Any]:
        return {
            "name": "StepFun TTS",
            "badge": "paid",
            "tag": "stepaudio-2.5-tts / step-tts-2 with voice controls",
            "env_vars": [
                {
                    "key": "STEPFUN_API_KEY",
                    "prompt": "StepFun API key",
                    "url": "https://platform.stepfun.ai/",
                },
            ],
        }

    def synthesize(
        self,
        text: str,
        output_path: str,
        *,
        voice: Optional[str] = None,
        model: Optional[str] = None,
        speed: Optional[float] = None,
        format: str = DEFAULT_RESPONSE_FORMAT,
        **extra: Any,
    ) -> str:
        api_key = _resolve_api_key()
        if not api_key:
            raise ValueError("STEPFUN_API_KEY not set. Configure StepFun in `hermes tools` or set it in .env.")

        cfg = _load_stepfun_config()
        selected_model = model or str(cfg.get("model") or "").strip() or DEFAULT_MODEL
        selected_voice = voice or str(cfg.get("voice") or "").strip() or DEFAULT_VOICE
        api_format = _format_for_api(format or str(cfg.get("response_format") or DEFAULT_RESPONSE_FORMAT))
        base_url = _resolve_base_url(cfg)

        payload: Dict[str, Any] = {
            "model": selected_model,
            "input": text,
            "voice": selected_voice,
            "response_format": api_format,
            **_optional_payload(cfg, selected_model),
        }
        if speed is not None:
            payload["speed"] = speed
        elif cfg.get("speed") is not None:
            payload["speed"] = cfg["speed"]

        response = requests.post(
            f"{base_url}/audio/speech",
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            json=payload,
            timeout=120,
        )
        response.raise_for_status()

        if payload.get("return_url"):
            result = response.json()
            url = result.get("url") or result.get("data", {}).get("url")
            if not url:
                raise RuntimeError("StepFun TTS return_url response did not contain an audio URL")
            download = requests.get(url, timeout=120)
            download.raise_for_status()
            audio_bytes = download.content
        else:
            audio_bytes = response.content

        if not audio_bytes:
            raise RuntimeError("StepFun TTS returned empty audio data")
        with open(output_path, "wb") as fh:
            fh.write(audio_bytes)
        return output_path


def register(ctx: Any) -> None:
    """Plugin entry point."""
    ctx.register_tts_provider(StepFunTTSProvider())
