<div style="background-color: #ffffff; color: #000000; padding: 10px;">
<img src="00_aisc/img/logo_aisc_bmftr.jpg" alt="AI Service Centre logo">
<h1>Pilotprojekt Mathe Problem Generierung</h1>
</div>

Tools und Experimente zur Generierung und Kategorisierung von Mathematikaufgaben, plus eine Open WebUI/Ollama-Pipeline für persona-basierte deutsche Textaufgaben.

## Features

- **Themenvisualisierung**: Sentence-Transformer-Embeddings + PCA zur Clusterung themenbezogener Texte.
- **Persona-gesteuerte Generierung**: Open WebUI-Pipeline, die deutsche Lehrer-Prompts und zufällige Personas injiziert.
- **Notebooks inklusive**: Explorations-Workflows für BERT-Topic-Modelling und Persona-Math-Generierung.

## Setup und Installation

### Voraussetzungen

- Docker und Docker Compose
- NVIDIA-GPU mit CUDA-Unterstützung (optional, aber für bessere Performance empfohlen)
- Python 3.10+ (für die lokale Themenvisualisierung)

### Schnellstart

1. Repository klonen:
   ```bash
   git clone <your-repo-url>
   cd levithias-math-problem-gen
   ```

2. Persona-Pipeline starten:
   ```bash
   cd persona_math
   python compose.py up
   ```

3. Anwendung aufrufen:
   - Open WebUI: `http://localhost:8080`
   - Ollama API: `http://localhost:11435`

### Lokale Themenvisualisierung

Erwartete Eingabe:
- Textdateien in `data/train/` mit Namen wie `THEMA__irgendwas.txt`

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python bert_topic/main.py
```

## Benutzerhandbuch

### Nutzung des Tools
1. Docker-Services in `persona_math/` mit `python compose.py up` starten.
2. Open WebUI öffnen und ein Ollama-Modell auswählen (Standard erwartet `llama3.1:70b`).
3. Eine Mathe-Textaufgabe anfordern, um die persona-basierte Generierung zu starten.

### Empfehlungen
- `OLLAMA_BASE_URL` in `persona_math/compose_openwebui.yaml` auf die Host-IP setzen.
- Wenn nur die Themenvisualisierung benötigt wird, Docker überspringen und lokal mit Python arbeiten.

## Einschränkungen

- **Modellverfügbarkeit**: Für beste Ergebnisse ist ein lokal installiertes Ollama-Modell nötig.
- **GPU-Abhängigkeit**: CPU-only ist möglich, aber deutlich langsamer.

## Referenzen

- [AI Service Centre Berlin Brandenburg](https://hpi.de/kisz)
- [Hasso Plattner Institute](https://hpi.de/kisz)

## Autor
- [Felix Boelter](https://hpi.de/kisz)

## Lizenz

MIT (see `LICENSE`)

---

## Danksagung
<img src="00_aisc/img/logo_bmftr_de.png" alt="BMTR logo" style="width:170px;"/>

Das [AI Service Centre Berlin Brandenburg](https://hpi.de/kisz) wird vom [Bundesministerium für Forschung, Technologie und Raumfahrt](https://www.bmbf.de/) unter dem Förderkennzeichen 01IS22092 gefördert.
