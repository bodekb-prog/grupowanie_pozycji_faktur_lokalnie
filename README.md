# Dokumentacja techniczna projektu
Aplikacja została zaprojektowana w celu bezpiecznej klasyfikacji grup kosztowych na podstawie faktur. Jest to aplikacja, która na podstawie informacji o kontrahencie i opisie pozycji z faktury przypisuje odpowiednią grupę kosztową do pozycji.   
Z uwagi na to, że model był trenowany na wrażliwych danych zostały one na potrzeby tego zadania zanonimizowane.  
Również dane wejściowe i wyjściowe na potrzeby tego zadania są zanonimizowane.  

**Oto pełna procedura:**

**1. Przygotowanie danych i anonimizacja (Jupyter Notebook)**
* Dane źródłowe (surowe teksty kontrahentów i opisów) nigdy nie opuszczają bezpiecznego środowiska lokalnego w formie jawnej.
* W skrypcie Jupyter zastosowano funkcję haszującą `SHA-256`, która zamienia tekst na nieodwracalne skróty (hashe).
* Dane po anonimizacji są zapisywane do pliku Excel.

**2. Trening i chmura (DigitalOcean Spaces)**
* Model (LinearSVC) oraz wektoryzator (TF-IDF) trenowane są na zahashowanych danych.
* Wygenerowane pliki modelu (`.pkl`) są wysyłane do chmury **DigitalOcean Spaces** i wersjonowane.
* W chmurze umieszczamy również plik `latest.txt`, który wskazuje aplikacji, która wersja modelu jest aktualnie "produkcyjna".

**3. Działanie aplikacji (Streamlit)**
* Aplikacja przy starcie łączy się z DigitalOcean przy użyciu kluczy API, odczytuje plik `latest.txt` i dynamicznie pobiera najnowszy model do pamięci RAM.
* Użytkownik przesyła uprzednio przygotowany plik Excel z hashami, który jest przetwarzany w pamięci (bez zapisu na dysku serwera).
* Model dokonuje predykcji grupy kosztowej, a aplikacja zwraca plik z wynikami, zachowując pełną anonimowość danych wejściowych.

**Zalety rozwiązania:**
* **Brak wycieku danych:** Model "nie wie", jakie firmy obsługuje – widzi tylko matematyczne reprezentacje hashy.
* **CI/CD:** Nowy model może być wdrożony bardzo szybko, podmieniając tylko pliki w chmurze, bez restartowania czy przebudowywania kodu aplikacji.