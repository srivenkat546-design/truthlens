"""Image-to-text OCR extraction module for TruthLens.

Extracts readable news headlines or article text from uploaded screenshots
and news clippings using RapidOCR (cross-platform ONNX), with a built-in
Windows.Media.Ocr fallback on Windows when RapidOCR is unavailable.
"""

from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
import platform
import subprocess
import tempfile
from typing import Optional, Tuple

import numpy as np
from PIL import Image, ImageOps


MAX_IMAGE_DIMENSION = 2400
MIN_IMAGE_DIMENSION = 40

_RAPID_OCR_INSTANCE = None


@dataclass
class OCRResult:
    success: bool
    extracted_text: str = ""
    engine_used: str = ""
    line_count: int = 0
    error_message: str = ""
    image_size: Tuple[int, int] = (0, 0)


def _get_rapid_ocr():
    """Lazily initialize and cache the RapidOCR engine."""
    global _RAPID_OCR_INSTANCE
    if _RAPID_OCR_INSTANCE is None:
        from rapidocr_onnxruntime import RapidOCR

        _RAPID_OCR_INSTANCE = RapidOCR()
    return _RAPID_OCR_INSTANCE


def _prepare_image(image_bytes: bytes) -> Image.Image:
    """Decode, auto-orient, and resize an uploaded image safely."""
    img = Image.open(BytesIO(image_bytes))
    img = ImageOps.exif_transpose(img)
    if img.mode not in ("RGB", "L"):
        img = img.convert("RGB")
    elif img.mode == "L":
        img = img.convert("RGB")

    width, height = img.size
    if width < MIN_IMAGE_DIMENSION or height < MIN_IMAGE_DIMENSION:
        raise ValueError(
            f"Image is too small ({width}x{height}px). Please upload a clearer screenshot or clipping."
        )

    if max(width, height) > MAX_IMAGE_DIMENSION:
        scale = MAX_IMAGE_DIMENSION / float(max(width, height))
        img = img.resize(
            (max(1, int(width * scale)), max(1, int(height * scale))),
            Image.Resampling.LANCZOS,
        )
    return img


def _extract_with_rapidocr(img: Image.Image) -> Tuple[str, int]:
    """Run RapidOCR on a prepared PIL image."""
    engine = _get_rapid_ocr()
    np_img = np.array(img)
    result, _ = engine(np_img)
    if not result:
        return "", 0

    # RapidOCR returns list of [box, text, confidence]
    lines = []
    for item in result:
        if len(item) >= 2 and isinstance(item[1], str):
            text_line = item[1].strip()
            if text_line:
                lines.append(text_line)
    return "\n".join(lines), len(lines)


def _extract_with_windows_ocr(image_bytes: bytes) -> Tuple[str, int]:
    """Fallback to built-in Windows.Media.Ocr via PowerShell on Windows."""
    if platform.system() != "Windows":
        raise RuntimeError("Windows OCR is only available on Windows.")

    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
        tmp_path = Path(tmp.name)
    try:
        img = Image.open(BytesIO(image_bytes)).convert("RGB")
        img.save(tmp_path, format="PNG")
        ps_script = f"""
Add-Type -AssemblyName System.Runtime.WindowsRuntime
$null = [Windows.Storage.StorageFile, Windows.Storage, ContentType=WindowsRuntime]
$null = [Windows.Graphics.Imaging.BitmapDecoder, Windows.Graphics.Imaging, ContentType=WindowsRuntime]
$null = [Windows.Media.Ocr.OcrEngine, Windows.Foundation, ContentType=WindowsRuntime]
function Await($WinRtTask, $ResultType) {{
    $asTask = ([System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object {{ $_.Name -eq 'AsTask' -and $_.GetParameters().Count -eq 1 -and $_.IsGenericMethod }})[0].MakeGenericMethod($ResultType)
    $netTask = $asTask.Invoke($null, @($WinRtTask))
    $netTask.Wait(-1) | Out-Null
    $netTask.Result
}}
$file = Await ([Windows.Storage.StorageFile]::GetFileFromPathAsync('{str(tmp_path).replace("'", "''")}')) ([Windows.Storage.StorageFile])
$stream = Await ($file.OpenAsync([Windows.Storage.FileAccessMode]::Read)) ([Windows.Storage.Streams.IRandomAccessStream])
$decoder = Await ([Windows.Graphics.Imaging.BitmapDecoder]::CreateAsync($stream)) ([Windows.Graphics.Imaging.BitmapDecoder])
$bitmap = Await ($decoder.GetSoftwareBitmapAsync()) ([Windows.Graphics.Imaging.SoftwareBitmap])
$engine = [Windows.Media.Ocr.OcrEngine]::TryCreateFromUserProfileLanguages()
$res = Await ($engine.RecognizeAsync($bitmap)) ([Windows.Media.Ocr.OcrResult])
Write-Output $res.Text
"""
        proc = subprocess.run(
            ["powershell", "-NoProfile", "-Command", ps_script],
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(proc.stderr.strip() or "Windows OCR failed.")
        text = proc.stdout.strip()
        lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
        return "\n".join(lines), len(lines)
    finally:
        tmp_path.unlink(missing_ok=True)


def extract_text_from_image(
    image_bytes: Optional[bytes],
    prefer_backend: str = "rapidocr",
) -> OCRResult:
    """Extract text from uploaded image bytes safely without crashing."""
    if not image_bytes:
        return OCRResult(
            success=False,
            error_message="No image data received. Please upload a PNG, JPG, JPEG, or WEBP image.",
        )

    try:
        img = _prepare_image(image_bytes)
    except ValueError as exc:
        return OCRResult(success=False, error_message=str(exc))
    except Exception:
        return OCRResult(
            success=False,
            error_message="Could not read the uploaded file as a valid image (PNG/JPG/WEBP).",
        )

    size = img.size
    errors = []

    if prefer_backend == "rapidocr":
        try:
            text, count = _extract_with_rapidocr(img)
            if text.strip():
                return OCRResult(
                    success=True,
                    extracted_text=text,
                    engine_used="RapidOCR",
                    line_count=count,
                    image_size=size,
                )
        except Exception as exc:
            errors.append(f"RapidOCR: {exc}")

    if platform.system() == "Windows":
        try:
            text, count = _extract_with_windows_ocr(image_bytes)
            if text.strip():
                return OCRResult(
                    success=True,
                    extracted_text=text,
                    engine_used="Windows OCR",
                    line_count=count,
                    image_size=size,
                )
        except Exception as exc:
            errors.append(f"Windows OCR: {exc}")

    if errors:
        return OCRResult(
            success=False,
            image_size=size,
            error_message="Failed to extract text from image (" + "; ".join(errors) + ").",
        )

    return OCRResult(
        success=False,
        image_size=size,
        error_message="No readable text was detected in the uploaded image. Try a clearer screenshot or paste the text directly.",
    )
