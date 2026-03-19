"""
Facebook MMS-TTS Türkçe Demo
Apple M3 üzerinde çalışan Türkçe Text-to-Speech demo.
Model: facebook/mms-tts-tur (VITS, 36M parametre)
"""

import torch
import scipy.io.wavfile
from transformers import VitsModel, AutoTokenizer
import subprocess
import time


def generate(model, tokenizer, text, filename, label):
    print(f"\n{label}")
    print(f"   Metin: {text[:60]}...")

    inputs = tokenizer(text, return_tensors="pt")

    start = time.time()
    with torch.no_grad():
        output = model(**inputs).waveform

    audio = output.squeeze().numpy()
    sample_rate = model.config.sampling_rate
    duration = len(audio) / sample_rate
    elapsed = time.time() - start

    scipy.io.wavfile.write(filename, rate=sample_rate, data=audio)
    print(f"   ✅ {filename} ({duration:.1f}s ses, {elapsed:.1f}s'de üretildi)")
    return filename


def main():
    print("🎤 Facebook MMS-TTS Türkçe Demo")
    print("=" * 45)

    print("\n📦 Model indiriliyor/yükleniyor...")
    start = time.time()
    model = VitsModel.from_pretrained("facebook/mms-tts-tur")
    tokenizer = AutoTokenizer.from_pretrained("facebook/mms-tts-tur")
    print(f"✅ Model yüklendi ({time.time() - start:.1f}s)")

    demos = [
        (
            "🇹🇷 Demo 1: Karşılama",
            "Merhaba, ben bir yapay zeka metin okuma modeliyim. "
            "Türkçe konuşabiliyorum.",
            "output_tr_merhaba.wav",
        ),
        (
            "🇹🇷 Demo 2: İstanbul",
            "İstanbul, iki kıtayı birbirine bağlayan eşsiz bir şehirdir. "
            "Boğaziçi Köprüsünden bakıldığında muhteşem bir manzara sunar.",
            "output_tr_istanbul.wav",
        ),
        (
            "🇹🇷 Demo 3: Teknoloji",
            "Yapay zeka teknolojileri her geçen gün gelişiyor. "
            "Metin okuma sistemleri artık insan sesine çok yakın sonuçlar üretebiliyor.",
            "output_tr_teknoloji.wav",
        ),
        (
            "🇹🇷 Demo 4: Hava durumu",
            "Bugün hava güneşli ve sıcak olacak. "
            "Rüzgar kuzeyden hafif esecek. "
            "En yüksek sıcaklık yirmi beş derece bekleniyor.",
            "output_tr_hava.wav",
        ),
    ]

    files = []
    for label, text, filename in demos:
        f = generate(model, tokenizer, text, filename, label)
        files.append((label, f))

    print("\n" + "=" * 45)
    print("📂 Oluşturulan dosyalar:")
    for label, f in files:
        print(f"   • {f}")

    print("\n🔊 Sırayla çalınıyor...")
    for label, f in files:
        print(f"   ▶ {label}")
        try:
            subprocess.run(["afplay", f], check=True)
        except Exception:
            print(f"   ⚠️  {f} çalınamadı")
            break


if __name__ == "__main__":
    main()
