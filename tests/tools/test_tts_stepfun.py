from __future__ import annotations


class _FakeResponse:
    def __init__(self, content=b"audio-bytes", status_code=200, payload=None):
        self.content = content
        self.status_code = status_code
        self._payload = payload or {}
        self.text = str(self._payload)
        self.headers = {"Content-Type": "audio/mpeg"}

    def raise_for_status(self):
        if self.status_code >= 400:
            import requests

            err = requests.HTTPError(f"HTTP {self.status_code}")
            err.response = self
            raise err

    def json(self):
        return self._payload


class TestStepFunTTSProvider:
    def test_synthesize_posts_stepfun_speech_request_and_writes_audio(self, monkeypatch, tmp_path):
        from plugins.tts.stepfun import StepFunTTSProvider
        import plugins.tts.stepfun as stepfun_module

        monkeypatch.setenv("STEPFUN_API_KEY", "test-stepfun-key")
        calls = []

        def fake_post(url, *, headers, json, timeout):
            calls.append({"url": url, "headers": headers, "json": json, "timeout": timeout})
            return _FakeResponse(content=b"mp3-bytes")

        monkeypatch.setattr(stepfun_module.requests, "post", fake_post)
        out = tmp_path / "speech.mp3"

        written = StepFunTTSProvider().synthesize(
            "StepFun is online",
            str(out),
            voice="lively-girl",
            model="stepaudio-2.5-tts",
            speed=1.2,
            format="mp3",
        )

        assert written == str(out)
        assert out.read_bytes() == b"mp3-bytes"
        assert calls[0]["url"] == "https://api.stepfun.ai/step_plan/v1/audio/speech"
        assert calls[0]["headers"]["Authorization"] == "Bearer test-stepfun-key"
        assert calls[0]["json"]["model"] == "stepaudio-2.5-tts"
        assert calls[0]["json"]["voice"] == "lively-girl"
        assert calls[0]["json"]["input"] == "StepFun is online"
        assert calls[0]["json"]["response_format"] == "mp3"
        assert calls[0]["json"]["speed"] == 1.2

    def test_provider_surfaces_models_and_default_voice(self):
        from plugins.tts.stepfun import StepFunTTSProvider

        provider = StepFunTTSProvider()

        assert provider.default_model() == "stepaudio-2.5-tts"
        assert provider.default_voice() == "lively-girl"
        assert {m["id"] for m in provider.list_models()} >= {"stepaudio-2.5-tts", "step-tts-2"}
        assert any(v["id"] == "lively-girl" for v in provider.list_voices())
        assert provider.voice_compatible is True
