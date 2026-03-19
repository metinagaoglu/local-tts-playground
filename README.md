# TTS - Local Text-to-Speech

Local text-to-speech demos running on Apple Silicon (M3).

## Models

| Model | Languages | Parameters | Voices |
|-------|-----------|------------|--------|
| [Kokoro-82M](https://huggingface.co/hexgrad/Kokoro-82M) (ONNX) | EN, FR, ES, JA, IT, HI, PT, ZH | 82M | 54 |
| [Facebook MMS-TTS](https://huggingface.co/facebook/mms-tts-tur) (VITS) | TR (1100+ languages available) | 36M | 1 |

## Setup

```bash
bash setup.sh
```

or manually:

```bash
# macOS
brew install espeak-ng

# venv
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt

# Kokoro model files (~337MB)
curl -L -o kokoro-v1.0.onnx https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/kokoro-v1.0.onnx
curl -L -o voices-v1.0.bin https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/voices-v1.0.bin
```

> MMS-TTS model is automatically downloaded from HuggingFace on first run (~277MB).

## Usage

```bash
source venv/bin/activate

# Kokoro - Multilingual (EN, FR, ES, JA, IT...)
python demo.py

# MMS-TTS - Turkish
python demo_tr.py
```

## Demos

### demo.py - Kokoro-82M

Generates 3 samples with English female/male voices and different speed settings.

### demo_tr.py - Facebook MMS-TTS (Turkish)

Generates 4 Turkish speech samples from different text inputs.

## Performance (Apple M3)

| Model | ~Speed |
|-------|--------|
| Kokoro-82M | 3-4x realtime |
| MMS-TTS | 5-8x realtime |

## Licenses

- Kokoro-82M: Apache 2.0
- kokoro-onnx: MIT
- MMS-TTS: CC-BY-NC 4.0
