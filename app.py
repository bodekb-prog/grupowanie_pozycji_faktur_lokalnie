import streamlit as st
import pandas as pd
import os
import io
import joblib
import re
import hashlib
import textwrap

st.set_page_config(page_title="AI Klasyfikator Grup Kosztowych", layout="wide")

# ==========================================
# 1. FUNKCJA HASZUJĄCA
# ==========================================
def przygotuj_tekst_i_hash_inteligentny(tekst):
    if pd.isna(tekst):
        return ""
    text_str = str(tekst).strip().upper()
    tokeny = re.findall(r'[A-Z0-9]{2,}', text_str) 
    zaszyfrowane_slowa = []
    for t in tokeny:
        if t.isdigit() and len(t) > 4:
            continue
        hash_slowa = hashlib.sha256(t.encode('utf-8')).hexdigest()[:12]
        zaszyfrowane_slowa.append(hash_slowa)
    return " ".join(zaszyfrowane_slowa)

# ==========================================
# 2. LOKALNE ŁADOWANIE MODELU
# ==========================================
@st.cache_resource
def laduj_model_lokalny():
    models_dir = "models"
    with open(os.path.join(models_dir, "latest.txt"), "r") as f:
        wersja = f.read().strip()
    
    model_path = os.path.join(models_dir, f"model_svc_{wersja}.pkl")
    model = joblib.load(model_path)
    return model, wersja

try:
    model, aktualna_wersja = laduj_model_lokalny()
    st.sidebar.success(f"✓ Załadowano lokalny model: {aktualna_wersja}")
except Exception as e:
    st.sidebar.error(f"❌ Błąd ładowania modelu: {e}")
    model = None

# ==========================================
# 3. INTERFEJS UŻYTKOWNIKA I DOKUMENTACJA
# ==========================================
st.title("🤖 Inteligentne Przypisywanie Grup Kosztowych")
st.subheader("📖 Procedura procesu i bezpieczeństwa danych")

with st.expander("Kliknij, aby zobaczyć szczegółową dokumentację"):
    st.markdown(textwrap.dedent("""
    # 🤖 AI Klasyfikator Grup Kosztowych

    Aplikacja typu "Local-First" służąca do inteligentnej klasyfikacji grup kosztowych na podstawie danych z faktur. Projekt został zaprojektowany z myślą o maksymalnej prywatności – dane surowe są przetwarzane wyłącznie w pamięci operacyjnej (RAM) i nigdy nie opuszczają bezpiecznego, lokalnego środowiska w formie jawnej.

    ## 🚀 Kluczowe funkcjonalności

    * **Prywatność (Privacy-by-Design):** Wykorzystanie funkcji haszującej `SHA-256` w locie. Surowe dane kontrahentów i opisy są anonimizowane przed przekazaniem do modelu.
    * **Lokalne przetwarzanie:** Aplikacja działa w pełni offline. Brak zależności od chmury czy zewnętrznych API.
    * **Wydajność:** Wykorzystanie `scikit-learn Pipeline` (`TfidfVectorizer` + `LinearSVC`) zapewnia szybką i precyzyjną klasyfikację.
    * **Wygoda użytkowania:** Automatyczne wczytywanie najnowszej wersji modelu z folderu `/models` na podstawie pliku `latest.txt`.
    * **Łatwa integracja:** Możliwość pobrania wyników jako plik Excel lub błyskawicznego kopiowania do schowka.

    ## 🔐 Bezpieczeństwo danych
    - Aplikacja realizuje rygorystyczne zasady ochrony danych:
    - Brak persistencji: Surowe dane tekstowe nie są zapisywane na dysku serwera.
    - Haszowanie: Wszystkie dane wejściowe przechodzą proces anonimizacji kryptograficznej przed dokonaniem predykcji.
    - Tryb Offline: Architektura eliminuje ryzyko wycieku danych podczas transmisji sieciowej.

    ## 📈 Jak to działa?
    1. Wczytanie: Użytkownik przesyła plik Excel zawierający kolumny Kontrahent oraz Opis.
    2. Haszowanie: Aplikacja automatycznie zamienia tekst na hashe SHA-256 w pamięci RAM.
    3. Predykcja: Model AI klasyfikuje i przypisuje grupę kosztową na podstawie zahaszowanych tokenów.
    4. Wynik: Użytkownik otrzymuje gotową tabelę z wynikami.

    ## 🛠 Instalacja i uruchomienie

    **Uwaga:** Projekt jest dostarczany jako szkielet aplikacji.

    ### Krok 1: Przygotowanie środowiska
    1. Sklonuj repozytorium: `git clone [https://github.com/bodekb-prog/grupowanie_pozycji_faktur_lokalnie.git](https://github.com/bodekb-prog/grupowanie_pozycji_faktur_lokalnie.git)`
    2. Zainstaluj zależności: `pip install -r requirements.txt`
    3. Utwórz folder `models/` w głównym katalogu projektu.

    ### Krok 2: Trening modelu
    1. Otwórz `trening_modelu.ipynb` i wytrenuj model na własnych danych.
    2. Zapisz wygenerowany plik modelu (`.pkl`) w folderze `models/`.
    3. W pliku `models/latest.txt` wpisz nazwę swojego pliku z modelem.

    ### Krok 3: Struktura katalogów
    Upewnij się, że projekt ma następującą strukturę:
    ```text
    /projekt
    ├── app.py
    ├── models/
    │   ├── latest.txt          # Zawiera nazwę pliku z modelem, np: v1
    │   └── model_svc_v1.pkl    # Twój plik modelu (joblib)
    └── ...
    ```

    ### Krok 4: Uruchomienie aplikacji
    1. Uruchom aplikację:
    ```bash
    streamlit run app.py
    ```
"""))

st.markdown("### Wgraj surowe dane")
st.info("Aplikacja automatycznie przeprowadzi anonimizację hashami SHA-256 przed analizą.")

uploaded_file = st.file_uploader("Wgraj plik Excel (.xlsx) z fakturami", type=["xlsx"])

if uploaded_file is not None:
    df_input = pd.read_excel(uploaded_file)
    
    if not all(col in df_input.columns for col in ['Kontrahent', 'Opis']):
        st.error("❌ Błąd! Plik musi zawierać kolumny: 'Kontrahent' oraz 'Opis'.")
    else:
        st.success(f"✓ Pomyślnie wczytano {len(df_input)} wierszy.")
        
        if st.button("🚀 Przeprowadź predykcję"):
            if model is None:
                st.error("Model AI nie jest dostępny.")
            else:
                with st.spinner("Haszowanie i analiza danych..."):
                    # Haszowanie w locie
                    kontrahent_hash = df_input['Kontrahent'].apply(przygotuj_tekst_i_hash_inteligentny)
                    opis_hash = df_input['Opis'].apply(przygotuj_tekst_i_hash_inteligentny)
                    nowe_predykcje = model.predict(kontrahent_hash + " " + opis_hash)
                    
                    df_output = df_input.copy()
                    df_output['Grupa'] = nowe_predykcje
                    df_output = df_output[['Kontrahent', 'Opis', 'Grupa']]
                    
                    st.subheader("📊 Podgląd wyników:")
                    st.dataframe(df_output.head(15), use_container_width=True)
                    
                    # --- PRZYCISKI DO POBIERANIA I SCHOWKA ---
                    buffer = io.BytesIO()
                    with pd.ExcelWriter(buffer, engine='openpyxl') as writer:
                        df_output.to_excel(writer, index=False)
                    buffer.seek(0)
                    
                    st.download_button(
                        label="📥 Pobierz uzupełniony plik Excel",
                        data=buffer,
                        file_name="Wyniki_Predykcji_AI.xlsx",
                        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                        use_container_width=True
                    )
                    st.write("")

                    tekst_cala_tabela = df_output.to_csv(sep='\t', index=False)
                    js_cala_tabela = tekst_cala_tabela.replace('\\', '\\\\').replace('`', '\\`').replace('$', '\\$')

                    tekst_tylko_grupa = df_output['Grupa'].to_csv(sep='\t', index=False)
                    js_tylko_grupa = tekst_tylko_grupa.replace('\\', '\\\\').replace('`', '\\`').replace('$', '\\$')

                    html_button_grupa = f"""
                    <script>
                    function kopiujGrupe() {{
                        const tekst = `{js_tylko_grupa}`;
                        navigator.clipboard.writeText(tekst).then(function() {{
                            const btn = document.getElementById("copyBtnGrupa");
                            btn.innerText = "✨ Skopiowano samą kolumnę Grupa!";
                            btn.style.backgroundColor = "#2ecc71";
                            setTimeout(function() {{
                                btn.innerText = "📋 Kopiuj TYLKO kolumnę Grupa (pod CTRL+V)";
                                btn.style.backgroundColor = "#0072b2";
                            }}, 3000);
                        }});
                    }}
                    </script>
                    <button id="copyBtnGrupa" onclick="kopiujGrupe()" style="width: 100%; height: 45px; background-color: #0072b2; color: white; border: none; border-radius: 5px; font-size: 16px; font-weight: 500; cursor: pointer; font-family: sans-serif;">📋 Kopiuj TYLKO kolumnę Grupa (pod CTRL+V)</button>
                    """
                    st.components.v1.html(html_button_grupa, height=55)
                    st.write("")

                    html_button_calosc = f"""
                    <script>
                    function kopiujCalosc() {{
                        const tekst = `{js_cala_tabela}`;
                        navigator.clipboard.writeText(tekst).then(function() {{
                            const btn = document.getElementById("copyBtnCalosc");
                            btn.innerText = "✨ Skopiowano całą zaszyfrowaną tabelę!";
                            btn.style.backgroundColor = "#2ecc71";
                            setTimeout(function() {{
                                btn.innerText = "📋 Kopiuj CAŁĄ tabelę (Kontrahent, Opis, Grupa)";
                                btn.style.backgroundColor = "#ff4b4b";
                            }}, 3000);
                        }});
                    }}
                    </script>
                    <button id="copyBtnCalosc" onclick="kopiujCalosc()" style="width: 100%; height: 45px; background-color: #ff4b4b; color: white; border: none; border-radius: 5px; font-size: 16px; font-weight: 500; cursor: pointer; font-family: sans-serif;">📋 Kopiuj CAŁĄ tabelę (Kontrahent, Opis, Grupa)</button>
                    """
                    st.components.v1.html(html_button_calosc, height=55)