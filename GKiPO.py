import cv2
import numpy as np
import matplotlib.pyplot as plt
import requests
from io import BytesIO

def pobierz_zdjecie(url):
    """Pobiera zdjęcie z URL i konwertuje na format OpenCV."""
    # Serwer ma nas widzieć jako przeglądarke
    headers = {
        'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36'
    }
    
    try:
        response = requests.get(url, headers=headers)
        
        # Kod błędu jeśli serwer zwróci  błąd
        if response.status_code == 200:
            image_array = np.asarray(bytearray(response.content), dtype=np.uint8)
            img = cv2.imdecode(image_array, cv2.IMREAD_COLOR)
            return img
        else:
            print(f"Błąd pobierania! Kod statusu: {response.status_code}")
            return None
    except Exception as e:
        print(f"Wystąpił wyjątek: {e}")
        return None

def rysuj_histogramy(img, tytul="Histogram"):
    """Rysuje histogram jasności oraz dla kanałów RGB."""
    plt.figure(figsize=(12, 6))
    plt.suptitle(tytul, fontsize=16)

    # Grayscale
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    plt.subplot(1, 2, 1)
    plt.title("Histogram Jasności (Luminancja)")
    plt.xlabel("Jasność (0-255)")
    plt.ylabel("Liczba pikseli")
    hist_gray = cv2.calcHist([gray], [0], None, [256], [0, 256])
    plt.plot(hist_gray, color='black')
    plt.xlim([0, 256])
    plt.fill_between(range(256), hist_gray.flatten(), color='gray', alpha=0.3)

    # 2. Histogram kanałów
    plt.subplot(1, 2, 2)
    plt.title("Histogramy Kanałów RGB")
    plt.xlabel("Wartość")
    colors = ('b', 'g', 'r')
    labels = ('Niebieski', 'Zielony', 'Czerwony')
    
    for i, col in enumerate(colors):
        hist = cv2.calcHist([img], [i], None, [256], [0, 256])
        plt.plot(hist, color=col, label=labels[i])
        plt.xlim([0, 256])
    
    plt.legend()
    plt.tight_layout()
    plt.show()

def ocen_jakosc_histogramu(img):
    """
    Algorytm oceniający jakość na podstawie statystyk histogramu.
    Zwraca werdykt i flagę czy wymagana jest poprawa.
    """
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # Obliczanie statystyk  
    srednia_jasnosc = np.mean(gray)
    odchylenie_std = np.std(gray) # kontrast
    
    # Piksele przepalone i niedoświetlone 
    piksele_czarne = np.sum(gray == 0)
    piksele_biale = np.sum(gray == 255)
    total_pixels = gray.size
    
    procent_czerni = (piksele_czarne / total_pixels) * 100
    procent_bieli = (piksele_biale / total_pixels) * 100

    werdykt = []
    wymaga_poprawy = False

    print(f"\n--- Analiza Statystyczna ---")
    print(f"Średnia jasność: {srednia_jasnosc:.2f}")
    print(f"Kontrast (Std Dev): {odchylenie_std:.2f}")
    print(f"Clipping cieni: {procent_czerni:.2f}%")
    print(f"Clipping świateł: {procent_bieli:.2f}%")

    # Zasady oceniania  
    if srednia_jasnosc < 60:
        werdykt.append("Niedoświetlone (Underexposed) - histogram przesunięty w lewo.")
        wymaga_poprawy = True
    elif srednia_jasnosc > 195:
        werdykt.append("Prześwietlone (Overexposed) - histogram przesunięty w prawo.")
        wymaga_poprawy = True
    
    if odchylenie_std < 40:
        werdykt.append("Niski kontrast (Low Contrast) - histogram jest wąski.")
        wymaga_poprawy = True
    
    if procent_czerni > 2 or procent_bieli > 2:
         werdykt.append("Utrata detali (Clipping) - 'ucięty' wykres na krawędziach.")
         wymaga_poprawy = True

    if not werdykt:
        werdykt.append("Ekspozycja i kontrast poprawne.")

    return werdykt, wymaga_poprawy

def napraw_zdjecie(img):
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)

    # Stosujemy CLAHE tylko na kanale L (Luminancja/Jasność)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8,8))
    cl = clahe.apply(l)

    # Łączymy kanały z powrotem
    limg = cv2.merge((cl, a, b))
    
    # Konwersja z powrotem do BGR
    final = cv2.cvtColor(limg, cv2.COLOR_LAB2BGR)
    return final

# Główny loop

# URL do zdjęcia z Wikimedia Commons z Taj Mahal
# Przykład 1 (Dobre zdjęcie): 
url = "https://upload.wikimedia.org/wikipedia/commons/c/c8/Taj_Mahal_in_March_2004.jpg"
# Przykład 2 ciemne/niski kontrast
#url = "https://upload.wikimedia.org/wikipedia/commons/5/50/Fog_in_Wuppertal.jpg"

print(f"Pobieranie zdjęcia z: {url}...")
obraz = pobierz_zdjecie(url)

if obraz is not None:
    # 1. Wyświetl oryginał i jego histogramy
    cv2.imshow("Oryginal", obraz)
    rysuj_histogramy(obraz, "Histogramy Oryginału")

    # 2. Analiza jakości
    wynik_analizy, status_poprawy = ocen_jakosc_histogramu(obraz)
    print("\nWERDYKT:")
    for w in wynik_analizy:
        print(f"- {w}")

    # 3. Bonus: Naprawa
    if status_poprawy:
        print("\nPróba automatycznej naprawy zdjęcia (Algorytm CLAHE)...")
        obraz_poprawiony = napraw_zdjecie(obraz)
        
        cv2.imshow("Zdjęcie Poprawione", obraz_poprawiony)
        rysuj_histogramy(obraz_poprawiony, "Histogramy po korekcie")
        
        # Ponowna ocena po naprawie
        print("\n--- Ocena po naprawie ---")
        ocen_jakosc_histogramu(obraz_poprawiony)
    else:
        print("\nZdjęcie jest dobrej jakości, naprawa nie jest wymagana.")

    print("\nNaciśnij dowolny klawisz w oknie ze zdjęciem, aby zamknąć program.")
    cv2.waitKey(0)
    cv2.destroyAllWindows()