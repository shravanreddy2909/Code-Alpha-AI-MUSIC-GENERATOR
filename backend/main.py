"""FastAPI service for the existing LSTM music generator."""

from __future__ import annotations

import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from fastapi import BackgroundTasks, FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from music_model import (
    TrainingConfig,
    generate_tokens,
    load_checkpoint,
    load_corpus,
    save_checkpoint,
    tokens_to_midi,
    train_model,
)


ROOT = Path(__file__).resolve().parents[1]
FRONTEND_DIR = ROOT / "frontend"
DATASET_DIR = ROOT / "data" / "midi"
CHECKPOINT_PATH = ROOT / "artifacts" / "music_lstm.pt"
GENERATED_DIR = ROOT / "generated_music"
GENERATED_DIR.mkdir(parents=True, exist_ok=True)


class GenerateRequest(BaseModel):
    generated_length: int = Field(96, ge=16, le=256)
    temperature: float = Field(0.8, ge=0.2, le=1.8)
    tempo: int = Field(90, ge=40, le=180)
    seed_file: str | None = Field(default=None, max_length=260)


class TrainRequest(BaseModel):
    epochs: int = Field(30, ge=5, le=100)
    sequence_length: int = Field(32, ge=8, le=64)


class CorpusStore:
    def __init__(self, directory: Path):
        self.directory = directory.resolve(strict=False)
        self._lock = threading.Lock()
        self.corpus: list[list[str]] = []
        self.usable_files: list[Path] = []
        self.diagnostics: list[Any] = []
        self.loaded = False

    def load(self, force: bool = False):
        with self._lock:
            if not self.loaded or force:
                self.corpus, self.usable_files, self.diagnostics = load_corpus(self.directory)
                self.loaded = True
        return self.corpus, self.usable_files, self.diagnostics

    def summary(self) -> dict[str, Any]:
        corpus, usable, diagnostics = self.load()
        return {
            "directory": str(self.directory),
            "total_files": len(diagnostics),
            "usable_files": len(usable),
            "rejected_files": len(diagnostics) - len(usable),
            "files": [
                {
                    "name": path.name,
                    "path": str(path),
                    "status": item.status,
                    "note_events": item.note_count,
                    "error": item.error,
                }
                for path, item in zip([item.path for item in diagnostics], diagnostics)
            ],
        }


class ModelStore:
    def __init__(self, checkpoint: Path):
        self.checkpoint = checkpoint
        self._lock = threading.Lock()
        self.model = None
        self.token_to_id = None
        self.config = None

    def get(self):
        with self._lock:
            if self.model is None:
                if not self.checkpoint.exists():
                    raise FileNotFoundError("No trained checkpoint exists. Train the LSTM first.")
                self.model, self.token_to_id, self.config = load_checkpoint(self.checkpoint)
            return self.model, self.token_to_id, self.config

    def replace(self, model, token_to_id, config):
        with self._lock:
            self.model, self.token_to_id, self.config = model, token_to_id, config


app = FastAPI(title="AI Music Studio API", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["null", "http://localhost:8000", "http://127.0.0.1:8000", "http://localhost:8501", "http://127.0.0.1:8501"],
    allow_origin_regex=r"^https?://(localhost|127\.0\.0\.1)(:\d+)?$",
    allow_credentials=True,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

corpus_store = CorpusStore(DATASET_DIR)
model_store = ModelStore(CHECKPOINT_PATH)
training_lock = threading.Lock()
training_state: dict[str, Any] = {
    "status": "idle",
    "epoch": 0,
    "epochs": 0,
    "loss": None,
    "message": "Ready to train",
    "error": None,
}


def set_training_state(**values):
    with training_lock:
        training_state.update(values)


def current_training_state() -> dict[str, Any]:
    with training_lock:
        return dict(training_state)


def run_training(request: TrainRequest):
    try:
        corpus, _, _ = corpus_store.load()
        if not corpus:
            raise ValueError("No usable MIDI files are available for training.")
        config = TrainingConfig(epochs=request.epochs, sequence_length=request.sequence_length)

        def progress(value: float, message: str):
            loss_text = message.rsplit("loss ", 1)[-1]
            set_training_state(
                epoch=int(round(value * config.epochs)),
                epochs=config.epochs,
                loss=float(loss_text),
                message=message,
            )

        model, token_to_id, losses = train_model(corpus, config, progress)
        save_checkpoint(CHECKPOINT_PATH, model, token_to_id, config)
        model_store.replace(model, token_to_id, config)
        set_training_state(status="complete", epoch=config.epochs, epochs=config.epochs, loss=losses[-1], message="Training complete", error=None)
    except Exception as exc:
        set_training_state(status="error", message="Training failed", error=str(exc))


@app.get("/api/health")
def health():
    try:
        dataset = corpus_store.summary()
        return {
            "status": "ok",
            "model_checkpoint": CHECKPOINT_PATH.exists(),
            "device": str(__import__("music_model").DEVICE),
            "dataset": dataset,
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Health check failed: {exc}") from exc


@app.get("/api/dataset")
def dataset():
    try:
        return corpus_store.summary()
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Dataset scan failed: {exc}") from exc


@app.get("/api/training")
def training_status():
    return current_training_state()


@app.post("/api/train", status_code=202)
def train(request: TrainRequest, background_tasks: BackgroundTasks):
    state = current_training_state()
    if state["status"] == "running":
        raise HTTPException(status_code=409, detail="Training is already in progress.")
    set_training_state(status="running", epoch=0, epochs=request.epochs, loss=None, message="Preparing training sequences", error=None)
    background_tasks.add_task(run_training, request)
    return {"status": "started", "message": "Training started", "epochs": request.epochs}


@app.post("/api/generate")
def generate(request: GenerateRequest):
    state = current_training_state()
    if state["status"] == "running":
        raise HTTPException(status_code=409, detail="Please wait for training to finish before generating music.")
    try:
        corpus, usable_files, _ = corpus_store.load()
        model, token_to_id, config = model_store.get()
        if request.seed_file:
            matching = [index for index, path in enumerate(usable_files) if path.name == request.seed_file]
            if not matching:
                raise HTTPException(status_code=404, detail=f"Seed MIDI file not found: {request.seed_file}")
            seed = corpus[matching[0]][: config.sequence_length]
        else:
            seed = corpus[0][: config.sequence_length]
        generated = generate_tokens(model, token_to_id, seed, request.generated_length, request.temperature)
        filename = f"music_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:8]}.mid"
        output_path = GENERATED_DIR / filename
        midi_bytes = tokens_to_midi(generated, output_path, request.tempo)
        return {
            "status": "complete",
            "filename": filename,
            "download_url": f"/api/download/{filename}",
            "generated_events": len(generated),
            "tempo": request.tempo,
            "size_bytes": len(midi_bytes),
        }
    except HTTPException:
        raise
    except FileNotFoundError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Music generation failed: {exc}") from exc


@app.get("/api/generated")
def generated():
    files = []
    for path in sorted(GENERATED_DIR.glob("*.mid"), key=lambda item: item.stat().st_mtime, reverse=True):
        files.append({
            "filename": path.name,
            "download_url": f"/api/download/{path.name}",
            "size_bytes": path.stat().st_size,
            "created_at": datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc).isoformat(),
        })
    return {"files": files}


@app.get("/api/download/{filename}")
def download(filename: str):
    if Path(filename).name != filename or Path(filename).suffix.lower() != ".mid":
        raise HTTPException(status_code=400, detail="Only generated .mid files can be downloaded.")
    path = (GENERATED_DIR / filename).resolve(strict=False)
    if GENERATED_DIR.resolve() not in path.parents or not path.is_file():
        raise HTTPException(status_code=404, detail="Generated MIDI file not found.")
    return FileResponse(path, media_type="audio/midi", filename=path.name)


@app.get("/", include_in_schema=False)
def frontend():
    return FileResponse(FRONTEND_DIR / "index.html")


@app.get("/style.css", include_in_schema=False)
def frontend_stylesheet():
    return FileResponse(FRONTEND_DIR / "style.css", media_type="text/css")


@app.get("/script.js", include_in_schema=False)
def frontend_script():
    return FileResponse(FRONTEND_DIR / "script.js", media_type="text/javascript")


app.mount("/static", StaticFiles(directory=FRONTEND_DIR), name="frontend-static")
