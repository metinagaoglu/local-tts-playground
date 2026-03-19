"""
Kokoro-82M TTS Demo
Apple M3 üzerinde çalışan Text-to-Speech demo.
Model: hexgrad/Kokoro-82M (ONNX)
"""

import soundfile as sf
from kokoro_onnx import Kokoro
import subprocess
import sys
import time


def main():
    print("🎤 Kokoro-82M TTS Demo")
    print("=" * 40)

    # Model yükleme
    print("\n📦 Model yükleniyor...")
    start = time.time()
    kokoro = Kokoro("kokoro-v1.0.onnx", "voices-v1.0.bin")
    print(f"✅ Model yüklendi ({time.time() - start:.1f}s)")

    # --- Demo 1: İngilizce ---
    print("\n🇬🇧 Demo 1: İngilizce")
    text_en = (
        "Hello! This is a demonstration of the Kokoro text to speech model, "
        "running locally on Apple Silicon. "
        "The model has only 82 million parameters, "
        "but produces remarkably natural sounding speech."
    )
    print(f"   Metin: {text_en[:60]}...")

    start = time.time()
    samples, sample_rate = kokoro.create(
        text_en,
        voice="af_heart",
        speed=1.0,
        lang="en-us",
    )
    duration = len(samples) / sample_rate
    elapsed = time.time() - start
    sf.write("output_en.wav", samples, sample_rate)
    print(f"   ✅ output_en.wav ({duration:.1f}s ses, {elapsed:.1f}s'de üretildi)")

    # --- Demo 2: Farklı ses ---
    print("\n🎭 Demo 2: Erkek ses")
    text_male = (
        "Kokoro is an open weight text to speech model. "
        "It can run on CPU, GPU, or Apple Silicon with great performance."
    )
    print(f"   Metin: {text_male[:60]}...")

    start = time.time()
    samples, sample_rate = kokoro.create(
        text_male,
        voice="am_adam",
        speed=1.0,
        lang="en-us",
    )
    duration = len(samples) / sample_rate
    elapsed = time.time() - start
    sf.write("output_male.wav", samples, sample_rate)
    print(f"   ✅ output_male.wav ({duration:.1f}s ses, {elapsed:.1f}s'de üretildi)")

    # --- Demo 3: Hızlı konuşma ---
    print("\n⚡ Demo 3: Hızlı konuşma (1.3x)")
    start = time.time()
    samples, sample_rate = kokoro.create(
        "Speed can be adjusted from slow to fast. This is running at one point three times speed.",
        voice="af_bella",
        speed=1.3,
        lang="en-us",
    )
    duration = len(samples) / sample_rate
    elapsed = time.time() - start
    sf.write("output_fast.wav", samples, sample_rate)
    print(f"   ✅ output_fast.wav ({duration:.1f}s ses, {elapsed:.1f}s'de üretildi)")

    print("\n" + "=" * 40)
    print("📂 Oluşturulan dosyalar:")
    print("   • output_en.wav    - İngilizce kadın ses (af_heart)")
    print("   • output_male.wav  - İngilizce erkek ses (am_adam)")
    print("   • output_fast.wav  - Hızlı konuşma (af_bella)")

    # İlk dosyayı otomatik çal
    print("\n🔊 İlk dosya çalınıyor...")
    try:
        subprocess.run(["afplay", "output_en.wav"], check=True)
    except Exception as e:
        print(f"   ⚠️  Ses çalınamadı: {e}")
        print("   Manuel olarak WAV dosyalarını açabilirsiniz.")

    print("\n🎙️ Mevcut sesler:")
    print("   Kadın: af_heart, af_bella, af_nicole, af_sarah, af_sky, af_nova")
    print("   Erkek: am_adam, am_michael, am_echo, am_eric, am_liam, am_puck")


if __name__ == "__main__":
    main()
