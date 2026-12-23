# MikołAI Tyci Tyci

Polski syntezator mowy z jednym głosem męskim **Poziomka**. Wersja 0.3 ma **4 533 067 parametrów** i generuje dźwięk mono w 24 kHz. Synteza działa na CPU. Model zawiera własny generator fali.

[Wagi i próbki na Hugging Face](https://huggingface.co/cpral/MikolAI-Tyci-Tyci-4.53M-0.3-Polish-PL-TTS) · [Karta modelu](docs/model-card/README.md) · [Trening z pakietem Opus](docs/packed-training.md)

## Pierwsze nagranie

Użyj Pythona 3.10 lub nowszego. Poniższe polecenia instalują pakiet, pobierają plik `inference.pt` i zapisują pierwszą wypowiedź w `poziomka.wav`.

```bash
git clone https://github.com/adamo1139/mikolai-tts-tyci.git
cd mikolai-tts-tyci
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e . huggingface_hub
hf download cpral/MikolAI-Tyci-Tyci-4.53M-0.3-Polish-PL-TTS inference.pt --local-dir weights
OMP_NUM_THREADS=1 python -m tiny_voca.infer \
  --checkpoint weights/inference.pt --voice poziomka \
  --text "Dzień dobry! Spotkanie zaczyna się o 15:30." \
  --output poziomka.wav
```

Program domyślnie używa pierwszego głosu zapisanego w pliku z wagami. Dłuższy tekst możesz przekazać przez `--text-file tekst.txt` w kodowaniu UTF-8. Opcja `--speed 1.1` przyspiesza mowę, a `--speed 0.9` ją spowalnia.

## Synteza w Pythonie

Do czytania wielu tekstów wystarczy wczytać model raz. Moduł `wymowa` rozwija liczby, daty i popularne skróty oraz wyznacza głoski i akcent.

```python
import soundfile as sf
import torch
from tiny_voca.infer import load_model, match_frontend, speak_text

torch.set_num_threads(1)
path = "weights/inference.pt"
match_frontend(path)
model = load_model(path, device="cpu")
wav, _ = speak_text(model, "Dzień dobry! Jak się masz?", "poziomka", seed=42)
sf.write("poziomka.wav", wav.numpy(), model.config.sample_rate)
```

## Licencje

- Kod MikołAI Tyci Tyci jest dostępny na licencji [Apache 2.0](LICENSE).
- Wagi głosu Poziomka w wersji 0.3 są dostępne na licencji [OpenMDW 1.1](https://huggingface.co/cpral/MikolAI-Tyci-Tyci-4.53M-0.3-Polish-PL-TTS/blob/main/LICENSE).
