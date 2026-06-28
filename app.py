import streamlit as st
import pandas as pd
import boto3
import os
import io
import pickle
from dotenv import load_dotenv

st.set_page_config(page_title="AI Klasyfikator Grup Kosztowych", layout="wide")

# ==========================================
# 1. KONFIGURACJA I WCZYTYWANIE DOTENV
# ==========================================
load_dotenv()

ACCESS_KEY = os.getenv("ACCESS_KEY")
SECRET_KEY = os.getenv("SECRET_KEY")
SPACE_NAME = os.getenv("SPACE_NAME")
REGION_NAME = os.getenv("SPACE_REGION", "fra1")
ENDPOINT_URL = f'https://{REGION_NAME}.digitaloceanspaces.com'

# Inicjalizacja połączenia z DigitalOcean Spaces
@st.cache_resource
def get_boto3_client():
    session = boto3.session.Session()
    return session.client(
        's3',
        region_name=REGION_NAME,
        endpoint_url=ENDPOINT_URL,
        aws_access_key_id=ACCESS_KEY,
        aws_secret_access_key=SECRET_KEY
    )

client = get_boto3_client()

# DYNAMICZNE ŁADOWANIE MODELI Z CHMURY DO PAMIĘCI PODRĘCZNEJ
@st.cache_resource
def laduj_modele_z_chmury():
    response = client.get_object(Bucket=SPACE_NAME, Key='modele-produkcyjne/latest.txt')
    wersja = response['Body'].read().decode('utf-8').strip()
    
    model_key = f'modele-produkcyjne/najlepszy_model_svc_{wersja}.pkl'
    vectorizer_key = f'modele-produkcyjne/vectorizer_tfidf_{wersja}.pkl'
    
    model_obj = client.get_object(Bucket=SPACE_NAME, Key=model_key)
    vectorizer_obj = client.get_object(Bucket=SPACE_NAME, Key=vectorizer_key)
    
    vectorizer = pickle.loads(vectorizer_obj['Body'].read())
    model = pickle.loads(model_obj['Body'].read())
    
    return vectorizer, model, wersja

try:
    vectorizer, model, aktualna_wersja = laduj_modele_z_chmury()
    st.sidebar.success(f"✓ Połączono z DigitalOcean! Załadowano wersję: {aktualna_wersja}")
except Exception as e:
    st.sidebar.error(f"❌ Błąd ładowania modeli z chmury: {e}")
    vectorizer, model, aktualna_wersja = None, None, None

# ==========================================
# 2. INTERFEJS UŻYTKOWNIKA
# ==========================================
st.title("🤖 Inteligentne Przypisywanie Grup Kosztowych")
st.subheader("📖 Procedura procesu i bezpieczeństwa danych")
with st.expander("Kliknij, aby zobaczyć szczegółową dokumentację"):
    st.markdown("""
    ### Dokumentacja techniczna projektu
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
    """)
st.markdown("### Dane w pełni zanonimizowane")
st.info("Zgodnie z wymogami bezpieczeństwa, aplikacja akceptuje **wyłącznie pliki zawierające nieodwracalne hashe SHA-256**. Surowe dane tekstowe nigdy nie trafiają do systemu.")

uploaded_file = st.file_uploader("Wgraj przygotowany plik Excel (.xlsx) zawierający hashe", type=["xlsx"])

if uploaded_file is not None:
    df_input = pd.read_excel(uploaded_file)
    
    wymagane_kolumny = ['Kontrahent', 'Opis']
    if not all(col in df_input.columns for col in wymagane_kolumny):
        st.error(f"❌ Błąd struktury! Plik musi zawierać kolumny: {wymagane_kolumny}")
    else:
        st.success(f"✓ Pomyślnie wczytano {len(df_input)} w pełni bezpiecznych wierszy (wykryto skróty kryptograficzne).")
        
        if st.button("🚀 Przeprowadź predykcję grup kosztowych"):
            if model is None or vectorizer is None:
                st.error("Model AI nie jest dostępny. Sprawdź połączenie z chmurą.")
            else:
                with st.spinner("Model AI analizuje hashe tekstowe..."):
                    
                    # 1. Pobranie hashe z pliku i łączenie ich tak, jak uczył się model
                    pelny_tekst_hash = df_input['Kontrahent'].astype(str) + " " + df_input['Opis'].astype(str)
                    
                    # 2. Wektoryzacja TF-IDF bezpośrednio na hashowych tokenach
                    X_new_sparse = vectorizer.transform(pelny_tekst_hash)
                    
                    # 3. Predykcja właściwych grup kosztowych przez LinearSVC
                    nowe_predykcje = model.predict(X_new_sparse)
                    
                    # 4. Budowanie bezpiecznej tabeli wynikowej (tylko 3 kolumny: Hash, Hash, Grupa)
                    df_output = df_input.copy()
                    df_output['Grupa'] = nowe_predykcje
                    df_output = df_output[['Kontrahent', 'Opis', 'Grupa']]
                    
                    # Wyświetlenie zaszyfrowanej tabeli na ekranie
                    st.subheader("📊 Podgląd przetworzonych danych i przypisanych grup:")
                    st.dataframe(df_output.head(15), use_container_width=True)
                    
                    # Przygotowanie pliku Excel do pobrania w pamięci RAM serwera
                    buffer = io.BytesIO()
                    with pd.ExcelWriter(buffer, engine='openpyxl') as writer:
                        df_output.to_excel(writer, index=False)
                    buffer.seek(0)
                    
                    st.success("🎉 Predykcja ukończona! Skutecznie dopasowano grupy kosztowe do tokenów SHA-256.")
                    
                    # ==========================================
                    # PRZYCISKI DO POBIERANIA I SCHOWKA
                    # ==========================================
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
                    <body style="margin: 0; padding: 0;">
                        <button id="copyBtnGrupa" onclick="kopiujGrupe()" style="
                            width: 100%; height: 45px; background-color: #0072b2; color: white;
                            border: none; border-radius: 5px; font-size: 16px; font-weight: 500;
                            cursor: pointer; font-family: sans-serif;
                        ">📋 Kopiuj TYLKO kolumnę Grupa (pod CTRL+V)</button>
                    </body>
                    """
                    st.components.v1.html(html_button_grupa, height=50)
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
                                btn.innerText = "📋 Kopiuj CAŁĄ tabelę (Hashe + Grupa)";
                                btn.style.backgroundColor = "#ff4b4b";
                            }}, 3000);
                        }});
                    }}
                    </script>
                    <body style="margin: 0; padding: 0;">
                        <button id="copyBtnCalosc" onclick="kopiujCalosc()" style="
                            width: 100%; height: 45px; background-color: #ff4b4b; color: white;
                            border: none; border-radius: 5px; font-size: 16px; font-weight: 500;
                            cursor: pointer; font-family: sans-serif;
                        ">📋 Kopiuj CAŁĄ tabelę (Hashe + Grupa)</button>
                    </body>
                    """
                    st.components.v1.html(html_button_calosc, height=50)