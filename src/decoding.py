"""Greedy decoding (offline + streaming) with word-level timestamps.

Timestamps come from transducer emission times: when a non-blank token is
emitted at encoder frame f, its time is f * frame_duration (40 ms).
Characters are grouped into words at space tokens; a word's start is its
first character's emission time and its end is its last character's
emission time plus one frame (40 ms).
"""

from __future__ import annotations

import torch

from .frontend import StreamingMelFrontend


def emissions_to_words(emissions, tokenizer, frame_duration_s: float) -> list[dict]:
    """Group (token_id, frame_idx) emissions into words with timestamps."""
    words = []
    cur_chars: list[str] = []
    cur_start: float | None = None
    cur_end: float | None = None
    for token_id, frame_idx in emissions:
        t = frame_idx * frame_duration_s
        if token_id == tokenizer.blank_id:
            continue
        ch = tokenizer.tokens[token_id] if token_id < tokenizer.vocab_size else ""
        if ch == " ":
            if cur_chars:
                words.append({"word": "".join(cur_chars), "start": cur_start, "end": cur_end})
                cur_chars, cur_start, cur_end = [], None, None
            continue
        if cur_start is None:
            cur_start = t
        cur_chars.append(ch)
        cur_end = t + frame_duration_s
    if cur_chars:
        words.append({"word": "".join(cur_chars), "start": cur_start, "end": cur_end})
    return words


@torch.no_grad()
def greedy_decode_utterance(model, mel, lang_id: int, tokenizer, device, max_symbols_per_frame: int = 10):
    """Offline greedy decode of one utterance.

    mel: (T, n_mels) tensor on `device`.
    Returns (text, emissions, words).
    """
    model.eval()
    mel_lengths = torch.tensor([mel.shape[0]], device=device)
    lang_ids = torch.tensor([lang_id], device=device)
    enc, enc_lengths = model.encoder(mel.unsqueeze(0), mel_lengths, lang_ids)
    enc = enc[0, : int(enc_lengths[0])]  # (T', d)
    frame_duration = (
        model.cfg.frontend.hop_length
        * model.cfg.model.subsample_stride
        / model.cfg.frontend.sample_rate
    )
    emissions = _greedy_loop(model, enc, device, max_symbols_per_frame)
    text = tokenizer.decode([t for t, _ in emissions])
    words = emissions_to_words(emissions, tokenizer, frame_duration)
    return text, emissions, words


def _greedy_loop(model, enc, device, max_symbols_per_frame: int):
    """Run the greedy loop over encoder frames. enc: (T', d)."""
    emissions = []
    state = model.predictor.init_state(1, device)
    blank = torch.tensor([model.cfg.decoding.blank_id], device=device)
    pred_hidden, state = model.predictor.step(blank, state)
    for frame_idx in range(enc.shape[0]):
        enc_frame = enc[frame_idx : frame_idx + 1]  # (1, d)
        for _ in range(max_symbols_per_frame):
            logits = model.joint.forward_step(enc_frame, pred_hidden)
            token = int(torch.argmax(logits, dim=-1).item())
            if token == model.cfg.decoding.blank_id:
                break
            emissions.append((token, frame_idx))
            pred_hidden, state = model.predictor.step(
                torch.tensor([token], device=device), state
            )
    return emissions


class StreamingDecoder:
    """Chunk-wise streaming decoder with partial hypotheses.

    Feed raw 16 kHz PCM in any size chunks; the decoder buffers mel frames
    and runs the encoder every `chunk_ms` (80 ms by default). Each call
    returns the current partial hypothesis (text + words with timestamps).
    Call ``finalize()`` at end of stream for the final result.
    """

    def __init__(self, model, tokenizer, cfg, device, lang: str):
        self.model = model
        self.tokenizer = tokenizer
        self.cfg = cfg
        self.device = device
        self.lang = lang
        self.lang_id = model.encoder.lang_to_id[lang]
        self.model.eval()

        self.frontend = StreamingMelFrontend(cfg)
        self.chunk_mel_frames = max(1, cfg.model.chunk_ms * cfg.frontend.sample_rate // 1000 // cfg.frontend.hop_length)
        self.frame_duration_s = (
            cfg.frontend.hop_length * cfg.model.subsample_stride / cfg.frontend.sample_rate
        )
        self.max_symbols = cfg.decoding.max_symbols_per_frame
        self.reset()

    def reset(self) -> None:
        self.frontend.reset()
        self.enc_state = self.model.encoder.new_stream_state()
        self.pred_state = self.model.predictor.init_state(1, self.device)
        blank = torch.tensor([self.cfg.decoding.blank_id], device=self.device)
        with torch.no_grad():
            self.pred_hidden, self.pred_state = self.model.predictor.step(blank, self.pred_state)
        self._mel_buf = torch.zeros(0, self.cfg.frontend.n_mels)
        self._frame_idx = 0
        self.emissions: list[tuple[int, int]] = []

    @torch.no_grad()
    def _encode_and_decode(self, mel_frames: torch.Tensor) -> None:
        """Run encoder + greedy loop on mel frames; appends emissions."""
        if mel_frames.shape[0] == 0:
            return
        enc = self.model.encoder.forward_chunk(
            mel_frames.to(self.device), self.enc_state, self.lang_id
        )
        for i in range(enc.shape[0]):
            enc_frame = enc[i : i + 1]
            for _ in range(self.max_symbols):
                logits = self.model.joint.forward_step(enc_frame, self.pred_hidden)
                token = int(torch.argmax(logits, dim=-1).item())
                if token == self.cfg.decoding.blank_id:
                    break
                self.emissions.append((token, self._frame_idx))
                self.pred_hidden, self.pred_state = self.model.predictor.step(
                    torch.tensor([token], device=self.device), self.pred_state
                )
            self._frame_idx += 1

    def feed_pcm(self, pcm) -> dict:
        """Feed a PCM chunk (1-D float tensor/array, 16 kHz). Returns partial result."""
        if not isinstance(pcm, torch.Tensor):
            pcm = torch.tensor(pcm, dtype=torch.float32)
        mel = self.frontend.feed(pcm)
        if mel.shape[0]:
            self._mel_buf = torch.cat([self._mel_buf, mel], dim=0)
        while self._mel_buf.shape[0] >= self.chunk_mel_frames:
            chunk, self._mel_buf = (
                self._mel_buf[: self.chunk_mel_frames],
                self._mel_buf[self.chunk_mel_frames :],
            )
            self._encode_and_decode(chunk)
        return self.partial_result()

    def finalize(self) -> dict:
        """Flush remaining audio and return the final result."""
        tail = self.frontend.flush()
        if tail.shape[0]:
            self._mel_buf = torch.cat([self._mel_buf, tail], dim=0)
        if self._mel_buf.shape[0]:
            self._encode_and_decode(self._mel_buf)
            self._mel_buf = torch.zeros(0, self.cfg.frontend.n_mels)
        result = self.partial_result()
        result["is_final"] = True
        return result

    def partial_result(self) -> dict:
        text = self.tokenizer.decode([t for t, _ in self.emissions])
        words = emissions_to_words(self.emissions, self.tokenizer, self.frame_duration_s)
        return {"text": text, "words": words, "is_final": False, "n_frames": self._frame_idx}
