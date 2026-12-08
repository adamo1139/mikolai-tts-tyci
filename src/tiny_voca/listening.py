"""Fixed MikołAI listening set (evaluation prompts 01–22)."""

import torch

from .infer import speak_text

PROMPTS = (
    "Dzień dobry, to jest próbka nowego modelu. Jak brzmi?",
    "Czy stawka VAT na książki wynosi 5%, czy 8%?",
    "W 2026 roku do Krakowa przyjechało ponad 240 tys. turystów.",
    "Chrząszcz brzmi w trzcinie w Szczebrzeszynie, a źdźbło trawy drży na wietrze.",
    "Zdjęcie ogromnej truskawki ważącej tonę która leży na pokładzie drewnianego statku z XVI wieku. Statek płynie po oceanie. Dobra pogoda, parę chmurek.",
    "Akwarela przedstawiająca kolorową papugę, która się na ciebie patrzy",
    "Zdjęcie z wyjazdu turystycznego na pustynię Gobi. Na pierwszym planie jest wielbłąd dwugarbny, który patrzy się ze zdziwieniem na starą zardzewiałą pralkę z łuszczącą się niebieską farbą. Pogoda jest dobra, czyste niebo.",
    "Zdjęcie - za sterami samolotu Cessna 172, za szybą przednią widać Alpy zimą",
    "Punkt widzenia sportowca który jedzie na nartach, przed nim jest stok narciarski we włoskich Alpach, jedzie bardzo szybko i świat jest lekko rozmyty od prędkości. Zachodzące słońce rzuca żółte promienie na śnieg.",
    "Render 3d, okładka gry komputerowej przedstawiająca piramidy w Gizie w tle oraz animowane żółwie ninja z niebieską skórą na pierwszym planie",
    "Zdjęcie zrobione pod wodą na wakacjach, rafa koralowa niedaleko Australii",
    "Zdjęcie analogowe z 1982 roku przedstawiające szare matowe Porsche 911 SC, rocznik 1980. Samochód jest dobrze widoczny, a asfalt po którym się porusza jest rozmyty od prędkości. Detale samochodu oraz kierowca w kasku rajdowym są dobrze widoczni. Ujęcie z boku, zdjęcie wykonane techniką panoramowania.",
    "Akwarela przedstawiająca wspomnienia z odwiedzin Krakowa, widać na niej Zamek Królewski na Wawelu oraz rzekę Wisłę",
    "Zdjęcie marketingowe słuchawek nausznych Bluetooth, leżących na niebieskim materacu gumowym.",
    "Kobieta leży na trawie w długiej, obszernej sukience z motywem kwiatów i patrzy się w niebo.",
    "Mężczyzna leży na trawie w koszulce polo i dżinsach i patrzy się w niebo.",
    "Polska rodzina siedzi przy stole wigilijnym i rozmawia. Na dużym stole jest 12 potraw. Za nimi widać ubraną choinkę z bombkami i lampkami. Za oknem jest ciemno. Animacja komputerowa CGI, kadr z animowanego filmu o świętach.",
    "Koala siedzi na drzewie i je eukaliptusa, zdjęcie z instagrama.",
    "Wizyta w ZOO. Dwoje dzieci patrzy się na hipopotama który znajduje się za szybą, w dużym zbiorniku wodnym. Hipopotam energicznie płynie w ich stronę, co przeraża dzieci.",
    "Wypad na plażę. Na plaży są same parawany, bez ludzi. Morze jest bardzo niespokojne i fale są ogromne.",
    "Ogromny blok, relikt komunizmu. 860 metrów długości, 11 kondygnacji, wysokość 32 metry. Elewacja jest koloru pomarańczowego. Rzut z lotu ptaka. W tle widać inne, mniejsze bloki postkomunistyczne.",
    "Scena teatralna. Na niej, 4 osoby odgrywają sztukę dramatyczną.",
)


@torch.inference_mode()
def listening_samples(model):
    import wandb
    training = model.training
    model.eval()
    try:
        samples = {}
        for index, text in enumerate(PROMPTS, 1):
            wave, _ = speak_text(model, text, model.config.speakers[0], seed=index)
            samples[f"odsluch/prompt_{index:02}"] = wandb.Audio(
                wave.numpy(), sample_rate=model.config.sample_rate, caption=text)
        return samples
    finally:
        model.train(training)
