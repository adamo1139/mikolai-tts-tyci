# MikołAI Tyci Tyci 0.3

[Posłuchaj głosu Poziomka i pobierz wagi](https://huggingface.co/cpral/MikolAI-Tyci-Tyci-4.53M-0.3-Polish-PL-TTS)

| Właściwość | Wartość |
|---|---|
| Język | polski |
| Głos | `poziomka` |
| Liczba parametrów syntezy | 4 533 067 |
| Dźwięk | mono, 24 kHz |
| Krok treningu | 501 000 |
| Plik do syntezy | `inference.pt` |
| Licencja wag | [OpenMDW 1.1](https://huggingface.co/cpral/MikolAI-Tyci-Tyci-4.53M-0.3-Polish-PL-TTS/blob/main/LICENSE) |
| Licencja kodu | [Apache 2.0](../../LICENSE) |

## Trening

Model trenowano na ośmiu kartach RTX 3090 Ti na polskiej mowie syntetycznej wygenerowanej przez VoxCPM2. Pierwsze 100 000 kroków wykonano na około 206 godzinach nagrań. Następnie zbiór rozszerzono do około 1500 godzin. W ostatnich 100 000 krokach stopniowo zwiększano udział straty GAN.

## Wydajność na CPU

Synteza sześciu krótkich tekstów z karty na Hugging Face trwała łącznie 0,498 s dla 32,05 s dźwięku. Daje to **RTF 0,01554**. Pomiar obejmował przetworzenie tekstu i generowanie fali na jednym wątku Intel Core i7-11700K w PyTorch 2.9.0. Podano medianę z ośmiu przebiegów po rozgrzewce, bez ładowania wag i zapisu WAV.

## Ograniczenia

Wydanie obsługuje jeden głos. Przy nazwach obcych i nietypowych skrótach warto sprawdzić wymowę w odsłuchu. Długie teksty są dzielone na zdania, co może wpływać na rytm i pauzy.

[Instrukcja uruchomienia](../../README.md)
