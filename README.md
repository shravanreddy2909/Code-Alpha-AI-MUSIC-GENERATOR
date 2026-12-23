# 🎵 AI Music Studio – LSTM-Based MIDI Music Generator

AI Music Studio is a local full-stack AI music generation application that uses a custom-trained **PyTorch LSTM (Long Short-Term Memory) neural network** to generate musical sequences and export them as MIDI files.

The application combines a custom frontend built with HTML, CSS, and JavaScript with a FastAPI backend that integrates an existing deep-learning music generation pipeline.

## ✨ Features

- **AI Music Generation:** Generates new musical sequences using an LSTM neural network.
- **Custom Web Interface:** Responsive dark-themed studio dashboard built with vanilla HTML, CSS, and JavaScript.
- **Model Training:** Train the LSTM model using a MIDI dataset.
- **Temperature Sampling:** Control the creativity and randomness of generated music.
- **Custom Generation Settings:** Configure generation length, tempo, and optional seed MIDI files.
- **Training Monitoring:** Track training progress, epochs, and loss values.
- **MIDI Export:** Download generated compositions as `.mid` files.
- **Dataset Diagnostics:** View usable and rejected MIDI files.
- **Model Persistence:** Saves and reloads trained model checkpoints.

## 🧠 How It Works

The project uses a deep-learning-based music generation pipeline.

1. **Dataset Collection:** MIDI files are collected as the training dataset.
2. **Preprocessing:** The `music21` library parses MIDI files and converts musical notes into token sequences.
3. **Model Training:** A PyTorch LSTM learns patterns and relationships between musical notes.
4. **Sequence Generation:** The trained model predicts subsequent musical tokens based on previously generated tokens.
5. **Temperature Sampling:** Temperature controls the randomness of predictions.
6. **MIDI Conversion:** Generated tokens are converted back into musical sequences and exported as MIDI files.

## 🛠️ Tech Stack

| Technology | Purpose |
|---|---|
| Python | Backend and AI pipeline |
| PyTorch | LSTM neural network |
| music21 | MIDI preprocessing and conversion |
| FastAPI | Backend API and web server |
| HTML5 | Frontend structure |
| CSS3 | UI styling and responsiveness |
| JavaScript | Frontend interactions and API integration |
| Uvicorn | ASGI server |
| MIDI | Musical sequence storage and export |

## 📂 Project Structure

```text
AI-Music-Studio/
│
├── backend/
│   └── main.py
│
├── frontend/
│   ├── index.html
│   ├── style.css
│   └── script.js
│
├── data/
│   └── midi/
│
├── artifacts/
│   └── music_lstm.pt
│
├── generated_music/
│
├── music_model.py
├── requirements.txt
└── README.md
```

## 🚀 Installation & Setup

### Prerequisites

- Python 3.10+
- VS Code
- Git

### 1. Clone the Repository

```bash
git clone https://github.com/shravanreddy2909/Code-Alpha-3rdProject.git
```

### 2. Navigate to the Project Folder

```bash
cd Code-Alpha-3rdProject
```

### 3. Install Dependencies

```bash
python -m pip install -r requirements.txt
```

### 4. Start the FastAPI Server

```bash
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

### 5. Open the Application

Visit:

http://127.0.0.1:8000

The FastAPI server serves both the frontend and backend from the same origin.

### Development Mode

To automatically reload the server whenever code changes:

```bash
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000 --reload
```

## 🔌 API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/api/health` | Backend and model health status |
| GET | `/api/dataset` | MIDI dataset diagnostics |
| POST | `/api/train` | Start background model training |
| GET | `/api/training` | Retrieve training progress |
| POST | `/api/generate` | Generate a MIDI composition |
| GET | `/api/generated` | List generated MIDI files |
| GET | `/api/download/{filename}` | Download generated MIDI files |

## 🧩 LSTM Model Integration

The backend directly integrates the existing `music_model.py` implementation.

It reuses the following functions:

- `load_corpus()` – Loads and preprocesses MIDI training data.
- `load_checkpoint()` – Loads the trained LSTM checkpoint.
- `train_model()` – Trains the neural network.
- `generate_tokens()` – Generates musical token sequences.
- `tokens_to_midi()` – Converts generated sequences into MIDI files.

The trained checkpoint is loaded into memory through `ModelStore`, avoiding unnecessary model reloads during generation.

Training runs in a background task, updates its status through the API, saves the updated checkpoint, and refreshes the in-memory model.

## 🎼 Playback Information

The generated output is a MIDI file, not a rendered audio recording.

MIDI stores musical instructions such as notes and timing. To listen to generated compositions, download the `.mid` file and open it using a MIDI-compatible player or Digital Audio Workstation (DAW).

Audio rendering requires an additional synthesizer or SoundFont dependency.

## ✅ Project Verification

The following application components have been tested successfully:

- FastAPI application startup.
- Backend health endpoint.
- Real LSTM music generation.
- Generated MIDI file listing.
- MIDI file download functionality.

**Current Dataset Statistics**

| Metric | Count |
|---|---:|
| MIDI files found | 20 |
| Usable MIDI files | 20 |
| Rejected MIDI files | 0 |

## 🎯 Project Objective

The objective of AI Music Studio is to demonstrate how deep learning can be applied to music generation by learning musical patterns from MIDI datasets and generating new compositions through recurrent neural networks.

This project combines machine learning, backend development, API integration, and frontend engineering into a single full-stack AI application.

---

**Developed by:** [Shravan Reddy](https://github.com/shravanreddy2909)

**GitHub Repository:** [AI Music Studio](https://github.com/shravanreddy2909/Code-Alpha-3rdProject)
