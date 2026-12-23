# AI Music Studio

AI Music Studio is a local full-stack MIDI generator. The custom frontend is vanilla HTML, CSS, and JavaScript served by FastAPI. The backend reuses the existing PyTorch LSTM, `music21` preprocessing, checkpoint, temperature sampling, and MIDI export code in `music_model.py`.

## Run in VS Code

Open the project folder in a PowerShell terminal:

    cd "C:\Users\E SRINIVASULU\Desktop\Code alpha 3rd project"
    python -m pip install -r requirements.txt
    python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000

Then open http://127.0.0.1:8000. FastAPI serves the custom frontend and API from the same origin.

For auto-reload during development:

    python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000 --reload

## Project structure

- `backend/main.py` — FastAPI API and static frontend server
- `frontend/index.html` — dashboard markup
- `frontend/style.css` — responsive dark studio UI
- `frontend/script.js` — Fetch API integration and interactions
- `data/midi/` — MIDI training corpus
- `artifacts/music_lstm.pt` — existing trained LSTM checkpoint
- `generated_music/` — generated MIDI outputs
- `music_model.py` — existing LSTM and MIDI pipeline

## API endpoints

- `GET /api/health` — backend, checkpoint, device, and dynamic MIDI dataset status
- `GET /api/dataset` — parsed MIDI diagnostics and usable/rejected counts
- `POST /api/train` — starts background LSTM training with `epochs` and `sequence_length`
- `GET /api/training` — current training state, epoch, and loss
- `POST /api/generate` — generates and saves a MIDI using `generated_length`, `temperature`, `tempo`, and optional `seed_file`
- `GET /api/generated` — lists generated MIDI files
- `GET /api/download/{filename}` — securely downloads a generated `.mid` file

## LSTM integration

`backend/main.py` imports `load_corpus`, `load_checkpoint`, `train_model`, `generate_tokens`, and `tokens_to_midi` directly from the existing `music_model.py`. The checkpoint is loaded once and kept in memory by `ModelStore`, so generation requests do not reload the model. Training runs in a background task, updates `/api/training`, saves the checkpoint, and refreshes the in-memory model.

## Playback limitation

Generated output is MIDI, which contains musical instructions rather than audio samples. The frontend does not pretend a MIDI file is an audio file. It provides a real download control and explains that the file should be opened in a MIDI-capable player or DAW. Audio rendering would require a synthesizer/SoundFont dependency, which was not present in the existing project.

## Verification

The FastAPI root, health API, real LSTM generation endpoint, generated-file listing, and generated MIDI download endpoint have all been tested successfully. The current dataset reports 20 files found, 20 usable, and 0 rejected. The active frontend is `frontend/index.html`, served by `backend/main.py`.
