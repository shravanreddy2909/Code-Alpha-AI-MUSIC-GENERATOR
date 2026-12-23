# AI Music Studio

A full-stack AI music generation web application powered by a PyTorch LSTM model and `music21`. The backend serves both a REST API and a custom dark-themed studio interface built with vanilla HTML, CSS, and JavaScript.

## Features

- **LSTM Music Generation** — Generates new MIDI compositions using temperature-based sampling, configurable sequence length, tempo, and optional seed MIDI files.
- **Background Model Training** — Trigger LSTM training directly from the UI or API with live epoch and loss tracking.
- **MIDI Dataset Diagnostics** — Automatically scans `data/midi/` and reports usable vs. rejected MIDI files.
- **In-Memory Model Caching** — Loads the trained checkpoint once via `ModelStore` for fast generation without reloading weights on every request.
- **File Management & Download** — Lists generated `.mid` files and provides secure download endpoints.

## Tech Stack

- **Backend:** Python, FastAPI, Uvicorn
- **Machine Learning & Audio:** PyTorch (LSTM), `music21`
- **Frontend:** HTML5, CSS3, Vanilla JavaScript (Fetch API)

## Project Structure

```text
├── backend/
│   ├── __init__.py
│   └── main.py              # FastAPI server, API routes, and ModelStore
├── frontend/
│   ├── index.html           # Studio dashboard UI
│   ├── style.css            # Responsive dark studio styling
│   └── script.js            # Frontend API integration and interactions
├── data/
│   └── midi/                # MIDI training corpus
├── artifacts/
│   └── music_lstm.pt        # Trained PyTorch LSTM checkpoint
├── generated_music/         # Output directory for generated MIDI files
├── music_model.py           # Core LSTM architecture, preprocessing, and MIDI export
└── requirements.txt         # Python dependencies
```

## Getting Started

### Prerequisites

- Python 3.9+
- `pip`

### Installation & Running

1. Clone the repository:
   ```bash
   git clone https://github.com/shravanreddy2909/Code-Alpha-AI-MUSIC-GENERATOR.git
   cd Code-Alpha-AI-MUSIC-GENERATOR
   ```

2. Install dependencies:
   ```bash
   python -m pip install -r requirements.txt
   ```

3. Start the FastAPI server:
   ```bash
   python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
   ```
   For development with auto-reload:
   ```bash
   python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000 --reload
   ```

4. Open [http://127.0.0.1:8000](http://127.0.0.1:8000) in your browser.

## API Reference

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/api/health` | Returns backend, checkpoint, device, and dataset status |
| `GET` | `/api/dataset` | Returns parsed MIDI diagnostics and usable/rejected file counts |
| `POST` | `/api/train` | Starts background LSTM training (`epochs`, `sequence_length`) |
| `GET` | `/api/training` | Returns current training state, epoch, and loss |
| `POST` | `/api/generate` | Generates a MIDI file (`generated_length`, `temperature`, `tempo`, optional `seed_file`) |
| `GET` | `/api/generated` | Lists all generated `.mid` files |
| `GET` | `/api/download/{filename}` | Downloads a generated `.mid` file |

## Notes & Limitations

- **MIDI Output Format:** The model outputs standard `.mid` files containing musical instructions rather than raw audio waveforms. Open downloaded files in a MIDI-capable player or DAW (such as MuseScore, FL Studio, or GarageBand) for playback.
