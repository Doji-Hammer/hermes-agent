from __future__ import annotations

from pathlib import Path


class _FakeResponse:
    def __init__(self, payload, status_code=200, content=b""):
        self._payload = payload
        self.status_code = status_code
        self.content = content
        self.text = str(payload)

    def raise_for_status(self):
        if self.status_code >= 400:
            import requests

            err = requests.HTTPError(f"HTTP {self.status_code}")
            err.response = self
            raise err

    def json(self):
        return self._payload


class TestStepFunImageGenProvider:
    def test_text_to_image_posts_generation_request_and_caches_url(self, monkeypatch):
        from plugins.image_gen.stepfun import StepFunImageGenProvider
        import plugins.image_gen.stepfun as stepfun_module

        monkeypatch.setenv("STEPFUN_API_KEY", "test-stepfun-key")
        calls = []

        def fake_post(url, *, headers, json, timeout):
            calls.append({"url": url, "headers": headers, "json": json, "timeout": timeout})
            return _FakeResponse(
                {
                    "data": [
                        {
                            "url": "https://cdn.stepfun.example/generated.png",
                            "seed": 123,
                            "finish_reason": "success",
                        }
                    ]
                }
            )

        monkeypatch.setattr(stepfun_module.requests, "post", fake_post)
        monkeypatch.setattr(
            stepfun_module,
            "save_url_image",
            lambda url, prefix: Path("/tmp/stepfun_generated.png"),
        )

        result = StepFunImageGenProvider().generate("alpine lake", "landscape")

        assert result["success"] is True
        assert result["provider"] == "stepfun"
        assert result["model"] == "step-image-edit-2"
        assert result["image"] == "/tmp/stepfun_generated.png"
        assert result["modality"] == "text"
        assert calls[0]["url"] == "https://api.stepfun.ai/v1/images/generations"
        assert calls[0]["headers"]["Authorization"] == "Bearer test-stepfun-key"
        assert calls[0]["json"]["model"] == "step-image-edit-2"
        assert calls[0]["json"]["prompt"] == "alpine lake"
        # StepFun docs use height x width. Landscape is 768 high x 1360 wide.
        assert calls[0]["json"]["size"] == "768x1360"
        assert calls[0]["json"]["response_format"] == "url"

    def test_image_edit_posts_multipart_file_and_caches_b64(self, monkeypatch, tmp_path):
        from plugins.image_gen.stepfun import StepFunImageGenProvider
        import plugins.image_gen.stepfun as stepfun_module

        monkeypatch.setenv("STEPFUN_API_KEY", "test-stepfun-key")
        source = tmp_path / "input.png"
        source.write_bytes(b"fake-png-bytes")
        calls = []

        def fake_post(url, *, headers, data, files, timeout):
            calls.append({"url": url, "headers": headers, "data": data, "files": files, "timeout": timeout})
            image_file = files["image"]
            assert image_file.name == str(source)
            assert image_file.read() == b"fake-png-bytes"
            return _FakeResponse({"data": [{"b64_json": "ZmFrZS1pbWFnZQ==", "finish_reason": "success"}]})

        monkeypatch.setattr(stepfun_module.requests, "post", fake_post)
        monkeypatch.setattr(
            stepfun_module,
            "save_b64_image",
            lambda b64, prefix: Path("/tmp/stepfun_edited.png"),
        )

        result = StepFunImageGenProvider().generate(
            "make it cinematic",
            "portrait",
            image_url=str(source),
        )

        assert result["success"] is True
        assert result["provider"] == "stepfun"
        assert result["modality"] == "image"
        assert result["image"] == "/tmp/stepfun_edited.png"
        assert calls[0]["url"] == "https://api.stepfun.ai/v1/images/edits"
        assert calls[0]["data"]["model"] == "step-image-edit-2"
        assert calls[0]["data"]["prompt"] == "make it cinematic"
        # StepFun docs use height x width. Portrait is 1360 high x 768 wide.
        assert calls[0]["data"]["size"] == "1360x768"
