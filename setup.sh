#!/bin/bash
# Kokoro-82M TTS - Kurulum Scripti
# Kullanım: bash setup.sh

set -e

echo "🎤 Kokoro-82M TTS Kurulum"
echo "========================="

# 1. espeak-ng (macOS)
if [[ "$OSTYPE" == "darwin"* ]]; then
    if ! brew list espeak-ng &>/dev/null; then
        echo "📦 espeak-ng kuruluyor (brew)..."
        brew install espeak-ng
    else
        echo "✅ espeak-ng zaten kurulu"
    fi
elif [[ "$OSTYPE" == "linux"* ]]; then
    if ! command -v espeak-ng &>/dev/null; then
        echo "📦 espeak-ng kuruluyor (apt)..."
        sudo apt-get install -y espeak-ng
    else
        echo "✅ espeak-ng zaten kurulu"
    fi
fi

# 2. Python venv
if [ ! -d "venv" ]; then
    echo "🐍 Python venv oluşturuluyor..."
    python3 -m venv venv
else
    echo "✅ venv zaten mevcut"
fi

source venv/bin/activate
pip install -q -r requirements.txt

# 3. Model dosyaları
MODEL_URL="https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0"

if [ ! -f "kokoro-v1.0.onnx" ]; then
    echo "📥 Model indiriliyor (~310MB)..."
    curl -L -o kokoro-v1.0.onnx "$MODEL_URL/kokoro-v1.0.onnx"
else
    echo "✅ kokoro-v1.0.onnx zaten mevcut"
fi

if [ ! -f "voices-v1.0.bin" ]; then
    echo "📥 Sesler indiriliyor (~27MB)..."
    curl -L -o voices-v1.0.bin "$MODEL_URL/voices-v1.0.bin"
else
    echo "✅ voices-v1.0.bin zaten mevcut"
fi

echo ""
echo "✅ Kurulum tamamlandı!"
echo ""
echo "Kullanım:"
echo "  source venv/bin/activate"
echo "  python demo.py        # İngilizce demo"
echo "  python demo_tr.py     # Çoklu dil demo"
