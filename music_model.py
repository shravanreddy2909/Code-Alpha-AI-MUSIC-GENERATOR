"""MIDI preprocessing, LSTM training, generation, and MIDI export."""

from __future__ import annotations

import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
from torch import nn


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def require_music21():
    try:
        import music21  # noqa: F401
    except ImportError as exc:
        raise RuntimeError(
            "music21 is required for MIDI processing. Install dependencies with "
            "'pip install -r requirements.txt'."
        ) from exc


def _token(note) -> str:
    """Represent a music21 note/chord/rest, including its duration."""
    duration = round(float(note.duration.quarterLength), 3)
    if note.isRest:
        pitch = "REST"
    elif note.isChord:
        pitch = ".".join(sorted(p.nameWithOctave for p in note.pitches))
    else:
        pitch = note.pitch.nameWithOctave
    return f"{pitch}|{duration}"


def midi_to_tokens(path: Path) -> list[str]:
    require_music21()
    from music21 import chord, converter, note, stream

    score = converter.parse(str(path))
    tokens: list[str] = []
    for element in score.flatten().notesAndRests:
        if isinstance(element, (note.Note, note.Rest, chord.Chord)):
            tokens.append(_token(element))
    return tokens


@dataclass
class MidiDiagnostic:
    path: Path
    status: str
    note_count: int = 0
    error: str = ""


def find_midi_files(directory: Path) -> list[Path]:
    """Find .mid/.midi files recursively, including mixed-case extensions."""
    if not directory.exists() or not directory.is_dir():
        return []
    return sorted(
        (path for path in directory.rglob("*") if path.is_file() and path.suffix.lower() in {".mid", ".midi"}),
        key=lambda path: str(path).casefold(),
    )


def load_corpus(directory: Path) -> tuple[list[list[str]], list[Path], list[MidiDiagnostic]]:
    """Parse every discovered MIDI and return usable pieces plus a validation report."""
    directory = Path(directory).expanduser().resolve(strict=False)
    files = find_midi_files(directory)
    corpus: list[list[str]] = []
    usable: list[Path] = []
    diagnostics: list[MidiDiagnostic] = []
    for path in files:
        try:
            tokens = midi_to_tokens(path)
        except Exception as exc:
            diagnostics.append(MidiDiagnostic(path, "parse error", error=f"{type(exc).__name__}: {exc}"))
            continue
        if len(tokens) >= 3:
            corpus.append(tokens)
            usable.append(path)
            diagnostics.append(MidiDiagnostic(path, "valid", len(tokens)))
        else:
            diagnostics.append(MidiDiagnostic(path, "too short", len(tokens), "Contains fewer than 3 note/rest events."))
    return corpus, usable, diagnostics


def build_sequences(corpus: Iterable[list[str]], sequence_length: int) -> tuple[np.ndarray, np.ndarray, dict[str, int]]:
    all_tokens = [token for piece in corpus for token in piece]
    if not all_tokens:
        raise ValueError("The MIDI corpus is empty or could not be parsed.")
    vocabulary = sorted(set(all_tokens))
    token_to_id = {token: i for i, token in enumerate(vocabulary)}
    x_rows: list[list[int]] = []
    y_rows: list[int] = []
    for piece in corpus:
        ids = [token_to_id[token] for token in piece]
        for start in range(0, max(0, len(ids) - sequence_length)):
            x_rows.append(ids[start : start + sequence_length])
            y_rows.append(ids[start + sequence_length])
    if not x_rows:
        raise ValueError("The sequence length is longer than every MIDI piece.")
    return np.asarray(x_rows, dtype=np.int64), np.asarray(y_rows, dtype=np.int64), token_to_id


class MusicLSTM(nn.Module):
    def __init__(self, vocab_size: int, embedding_size: int = 128, hidden_size: int = 256):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_size)
        self.lstm = nn.LSTM(embedding_size, hidden_size, batch_first=True, num_layers=2, dropout=0.15)
        self.output = nn.Linear(hidden_size, vocab_size)

    def forward(self, x):
        embedded = self.embedding(x)
        output, _ = self.lstm(embedded)
        return self.output(output[:, -1, :])


@dataclass
class TrainingConfig:
    sequence_length: int = 32
    embedding_size: int = 128
    hidden_size: int = 256
    epochs: int = 30
    batch_size: int = 64
    learning_rate: float = 0.002
    seed: int = 42


def train_model(corpus: list[list[str]], config: TrainingConfig, progress=None):
    random.seed(config.seed)
    np.random.seed(config.seed)
    torch.manual_seed(config.seed)
    x, y, token_to_id = build_sequences(corpus, config.sequence_length)
    model = MusicLSTM(len(token_to_id), config.embedding_size, config.hidden_size).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
    loss_fn = nn.CrossEntropyLoss()
    dataset = torch.utils.data.TensorDataset(torch.from_numpy(x), torch.from_numpy(y))
    loader = torch.utils.data.DataLoader(dataset, batch_size=config.batch_size, shuffle=True)
    losses: list[float] = []
    model.train()
    for epoch in range(config.epochs):
        total_loss = 0.0
        for batch_x, batch_y in loader:
            batch_x, batch_y = batch_x.to(DEVICE), batch_y.to(DEVICE)
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(batch_x), batch_y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += loss.item() * len(batch_x)
        epoch_loss = total_loss / len(dataset)
        losses.append(epoch_loss)
        if progress:
            progress((epoch + 1) / config.epochs, f"Epoch {epoch + 1}/{config.epochs} · loss {epoch_loss:.3f}")
    return model, token_to_id, losses


def sample_next(logits: torch.Tensor, temperature: float) -> int:
    temperature = max(0.05, float(temperature))
    probabilities = torch.softmax(logits / temperature, dim=-1)
    return int(torch.multinomial(probabilities, 1).item())


def generate_tokens(model: MusicLSTM, token_to_id: dict[str, int], seed_tokens: list[str], count: int, temperature: float) -> list[str]:
    model.eval()
    id_to_token = {value: key for key, value in token_to_id.items()}
    sequence_length = model.lstm.input_size if False else len(seed_tokens)
    generated = list(seed_tokens)
    with torch.no_grad():
        for _ in range(count):
            ids = [token_to_id[token] for token in generated[-sequence_length:]]
            logits = model(torch.tensor([ids], dtype=torch.long, device=DEVICE))[0]
            generated.append(id_to_token[sample_next(logits, temperature)])
    return generated


def tokens_to_midi(tokens: list[str], output_path: Path, tempo: int = 90) -> bytes:
    require_music21()
    from music21 import chord, instrument, note, stream, tempo as tempo_module

    score = stream.Stream()
    score.append(tempo_module.MetronomeMark(number=tempo))
    score.append(instrument.Piano())
    for token in tokens:
        pitch, duration_text = token.rsplit("|", 1)
        duration = float(duration_text)
        if pitch == "REST":
            element = note.Rest(quarterLength=duration)
        elif "." in pitch:
            element = chord.Chord(pitch.split("."), quarterLength=duration)
        else:
            element = note.Note(pitch, quarterLength=duration)
        score.append(element)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    score.write("midi", fp=str(output_path))
    return output_path.read_bytes()


def save_checkpoint(path: Path, model: MusicLSTM, token_to_id: dict[str, int], config: TrainingConfig) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "token_to_id": token_to_id, "config": asdict(config)}, path)


def load_checkpoint(path: Path):
    checkpoint = torch.load(path, map_location=DEVICE, weights_only=False)
    config = TrainingConfig(**checkpoint["config"])
    model = MusicLSTM(len(checkpoint["token_to_id"]), config.embedding_size, config.hidden_size).to(DEVICE)
    model.load_state_dict(checkpoint["model"])
    return model, checkpoint["token_to_id"], config

