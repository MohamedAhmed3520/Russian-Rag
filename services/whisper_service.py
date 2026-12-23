from pathlib import Path
from typing import Any


ALLOWED_AUDIO_EXTENSIONS = {".wav", ".mp3", ".m4a", ".flac", ".ogg", ".webm"}


class WhisperValidationError(ValueError):
    pass


class WhisperFineService:
    def __init__(
        self,
        base_model: str = "openai/whisper-large-v3",
        adapter: str = "ma4389/Whisper-Fine",
        device: str = "auto",
        max_upload_mb: int = 25,
    ) -> None:
        self.base_model = base_model
        self.adapter = adapter
        self.device = device
        self.max_upload_bytes = max_upload_mb * 1024 * 1024
        self._processor = None
        self._model = None
        self._torch = None

    def validate_upload(self, file_name: str, file_bytes: bytes) -> None:
        suffix = Path(file_name).suffix.lower()
        if suffix not in ALLOWED_AUDIO_EXTENSIONS:
            raise WhisperValidationError(
                f"Unsupported audio format '{suffix or 'unknown'}'. Use WAV, MP3, M4A, FLAC, OGG, or WebM."
            )
        if not file_bytes:
            raise WhisperValidationError("The uploaded audio file is empty.")
        if len(file_bytes) > self.max_upload_bytes:
            raise WhisperValidationError(
                f"Audio exceeds the {self.max_upload_bytes // (1024 * 1024)} MB upload limit."
            )

    def _load(self) -> tuple[Any, Any, Any]:
        if self._model is not None:
            return self._processor, self._model, self._torch
        try:
            import torch
            import soundfile as sf
            from peft import PeftModel
            from transformers import WhisperForConditionalGeneration, WhisperProcessor
        except ImportError as exc:
            raise RuntimeError(
                "Whisper dependencies are missing. Install transformers, peft, torch, and soundfile."
            ) from exc

        selected_device = (
            torch.device("cuda" if torch.cuda.is_available() else "cpu")
            if self.device == "auto"
            else torch.device(self.device)
        )
        processor = WhisperProcessor.from_pretrained(self.base_model)
        base = WhisperForConditionalGeneration.from_pretrained(
            self.base_model,
            dtype=torch.float16 if selected_device.type == "cuda" else torch.float32,
        )
        model = PeftModel.from_pretrained(base, self.adapter)
        model.to(selected_device)
        model.eval()
        self._processor = processor
        self._model = model
        self._torch = torch
        return processor, model, torch

    def transcribe(self, file_name: str, file_bytes: bytes) -> str:
        self.validate_upload(file_name, file_bytes)
        processor, model, torch = self._load()
        import soundfile as sf

        import io

        try:
            audio, sample_rate = sf.read(io.BytesIO(file_bytes), dtype="float32")
        except Exception as exc:
            raise WhisperValidationError("The uploaded file could not be decoded as audio.") from exc
        if getattr(audio, "ndim", 1) > 1:
            audio = audio.mean(axis=1)

        if sample_rate != 16000:
            import numpy as np
            from scipy.signal import resample_poly
            from math import gcd

            divisor = gcd(int(sample_rate), 16000)
            audio = resample_poly(
                audio,
                16000 // divisor,
                int(sample_rate) // divisor,
            ).astype(np.float32)

        inputs = processor(
            audio,
            sampling_rate=16000,
            return_tensors="pt",
        )
        device = next(model.parameters()).device
        input_features = inputs.input_features.to(device)
        forced_decoder_ids = processor.get_decoder_prompt_ids(language="ru", task="transcribe")
        with torch.inference_mode():
            predicted_ids = model.generate(
                input_features=input_features,
                forced_decoder_ids=forced_decoder_ids,
            )
        text = processor.batch_decode(predicted_ids, skip_special_tokens=True)[0]
        return str(text).strip()
