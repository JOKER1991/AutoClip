import argparse
import json
import math
import re
import subprocess
import sys
import tempfile
import unicodedata
import urllib.parse
import xml.etree.ElementTree as ET
import zipfile
from dataclasses import dataclass
from difflib import SequenceMatcher
from pathlib import Path

from faster_whisper import WhisperModel


FPS = 30000 / 1001
MIN_KEEP_DURATION = 0.35
LONG_PAUSE_SECONDS = 1.0
PAUSE_EDGE_KEEP = 0.20
WORD_PAD_START = 0.20
WORD_PAD_END = 0.22
WORD_GAP_SPLIT = 0.72
SILENCE_MIN_DURATION = 0.55
SILENCE_THRESHOLD_DB = -32
REPEAT_SIMILARITY = 0.84
DOC_MATCH_SIMILARITY = 0.78
ENGLISH_DOC_MATCH_SIMILARITY = 0.55
MIN_REPEAT_TEXT_LEN = 10
OUTPUT_SPEED = 1.0
DOC_EXTENSIONS = (".docx", ".md")
SUPPORTED_TIMELINE_FORMATS = ("xml", "edl", "otio", "aaf")
TIMELINE_EXTENSIONS = {".xml", ".otio", ".otioz", ".edl", ".aaf"}
EDL_START_HANDLE_SECONDS = 0.0
EDL_END_HANDLE_SECONDS = 0.0
FALSE_START_MARKER_SCORE = 0.82
FALSE_START_MIN_GAP_SECONDS = 3.0
FALSE_START_MAX_GAP_SECONDS = 30.0
SHORT_FALSE_START_MAX_GAP_SECONDS = 1.6
PROTECTED_REPEAT_MAX_GAP_SECONDS = 2.5
PROTECTED_REPEAT_LOOKBACK_SECONDS = 18.0
PROTECTED_FALSE_START_MIN_SCORE_GAIN = 0.03
PROTECTED_FALSE_START_MAX_LEN_RATIO = 0.88
INTRA_SEGMENT_RESTART_MIN_PREFIX_TOKENS = 3
INTRA_SEGMENT_RESTART_MAX_PREFIX_TOKENS = 6
INTRA_SEGMENT_RESTART_MIN_GAP_SECONDS = 0.35
INTRA_SEGMENT_RESTART_MIN_EXTENSION_TOKENS = 2
DOC_GROUP_MAX_GAP_SECONDS = 10.0
DOC_GROUP_MAX_DOC_JUMP = 3
DOC_GROUP_MIN_AVG_SCORE = 0.50
DOC_GROUP_MIN_AVG_SCORE_WITH_ANCHOR = 0.40
DOC_GROUP_MIN_AVG_SCORE_MULTI = 0.42
DOC_ALIGN_MIN_SCORE = 0.30
DOC_ALIGN_MAX_SKIP = 14
DOC_ALIGN_MAX_GROUP = 8
FILLER_NORMALIZED = {"你呀", "ok", "okay", "ok啦", "ok了", "好了", "好啦", "嗯", "啊", "呃", "哦", "哈"}
MODEL_CACHE: dict[str, WhisperModel] = {}
KEEP_RANGE_REFINEMENTS: dict[str, list[tuple[float, float, float | None, float | None]]] = {
    "04": [
        (47.0, 50.5, 50.00, None),
    ],
    "CP_03": [
        (97.0, 109.0, None, 106.62),
        (140.0, 166.0, None, 151.95),
        (226.0, 232.0, None, 228.45),
    ],
    "CP_05": [
        (32.7, 40.9, 32.97, None),
        (96.3, 100.6, 96.65, None),
        (169.2, 180.0, None, 176.38),
        (182.5, 186.8, 182.84, None),
    ],
}


@dataclass
class Segment:
    start: float
    end: float
    text: str
    source: str = "speech"
    index: int = -1

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)


@dataclass
class CutRange:
    start: float
    end: float
    reason: str

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)


@dataclass
class WordSpan:
    start: float
    end: float
    text: str
    segment_index: int


def run(cmd: list[str], cwd: Path | None = None) -> subprocess.CompletedProcess:
    return subprocess.run(
        cmd,
        cwd=str(cwd) if cwd else None,
        text=True,
        capture_output=True,
        check=True,
    )


def ffprobe_json(input_path: Path) -> dict:
    result = run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration:stream=index,codec_type,codec_name,width,height,r_frame_rate,sample_rate,channels:stream_tags=rotate",
            "-of",
            "json",
            str(input_path),
        ]
    )
    return json.loads(result.stdout)


def ffprobe_media_metadata(input_path: Path) -> dict:
    result = run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_format",
            "-show_streams",
            "-print_format",
            "json",
            str(input_path),
        ]
    )
    return json.loads(result.stdout)


def read_docx_text(path: Path) -> str:
    with zipfile.ZipFile(path) as zf:
        data = zf.read("word/document.xml").decode("utf-8", "ignore")
    text = re.sub(r"<w:tab[^>]*/>", "\t", data)
    text = re.sub(r"</w:p>", "\n", text)
    text = re.sub(r"<[^>]+>", "", text)
    text = text.replace("\xa0", " ")
    text = text.replace("&quot;", '"')
    text = re.sub(r"\n+", "\n", text)
    lines = [line.strip() for line in text.splitlines()]
    return "\n".join(line for line in lines if line)


def read_markdown_text(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="ignore")


def read_doc_text(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix == ".docx":
        return read_docx_text(path)
    if suffix == ".md":
        return read_markdown_text(path)
    raise ValueError(f"Unsupported document format: {path.suffix}")


def normalize_numeric_id(raw_value: str) -> str:
    stripped = raw_value.lstrip("0")
    return stripped or "0"


def extract_leading_numeric_id(stem: str) -> tuple[str, str] | None:
    match = re.match(r"^(\d+)", stem)
    if not match:
        return None
    canonical = match.group(1)
    return normalize_numeric_id(canonical), canonical


def extract_numeric_id_anywhere(stem: str) -> str | None:
    match = re.search(r"(\d+)", stem)
    if not match:
        return None
    return normalize_numeric_id(match.group(1))


def strip_doc_titles(text: str) -> str:
    stripped = re.sub(r"《[^》]*》", "\n", text)
    stripped = re.sub(r"【[^】]*】", "", stripped)
    stripped = re.sub(r"\n{2,}", "\n", stripped)
    return stripped


def split_long_doc_clause(text: str) -> list[str]:
    if len(normalize_text(text)) <= 28:
        return [text]

    parts = re.split(r"[，,、；;]\s*", text)
    parts = [part.strip() for part in parts if part.strip()]
    if len(parts) <= 1:
        return [text]

    merged: list[str] = []
    buffer = parts[0]
    for part in parts[1:]:
        candidate = f"{buffer}，{part}"
        if len(normalize_text(buffer)) < 12:
            buffer = candidate
            continue
        if len(normalize_text(candidate)) <= 28:
            buffer = candidate
            continue
        merged.append(buffer)
        buffer = part
    if buffer:
        merged.append(buffer)
    return merged


def split_doc_sentences(text: str) -> list[str]:
    text = strip_doc_titles(text)
    chunks: list[str] = []
    for raw_line in text.splitlines():
        line = re.sub(r"\s+", " ", raw_line).strip()
        if not line:
            continue
        line_chunks = re.split(r"(?<=[\u3002\uff01\uff1f!?；;])\s*|[\n]+", line)
        for line_chunk in line_chunks:
            piece = line_chunk.strip()
            if not piece:
                continue
            chunks.extend(split_long_doc_clause(piece))
    cleaned: list[str] = []
    for chunk in chunks:
        value = chunk.strip().strip('"').strip()
        if not value:
            continue
        value = value.rstrip("。！？!?")
        if value:
            cleaned.append(value)
    return cleaned


def normalize_text(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).lower()
    text = re.sub(r"\s+", "", text)
    text = re.sub(r"[\u201c\u201d\"'`\u2019\u2018.,，。！？!?:：；;（）()\-—\[\]{}]", "", text)
    return text


def extract_english_doc_units(text: str) -> list[str]:
    text = strip_doc_titles(text)
    block_units: list[str] = []
    inline_units: list[str] = []
    current_block: list[str] = []

    for raw_line in text.splitlines():
        line = re.sub(r"\s+", " ", raw_line).strip()
        if not line:
            if current_block:
                block_units.append(" ".join(current_block))
                current_block = []
            continue

        ascii_letters = sum(ch.isascii() and ch.isalpha() for ch in line)
        cjk_letters = sum("\u4e00" <= ch <= "\u9fff" for ch in line)
        if ascii_letters >= 8 and cjk_letters <= 2:
            current_block.append(line.strip(' "\''))
        else:
            if current_block:
                block_units.append(" ".join(current_block))
                current_block = []

        for match in re.finditer(r"[A-Za-z][A-Za-z0-9 ,;:'-]{8,}[.!?]", line):
            inline_units.append(match.group(0).strip(' "\''))

    if current_block:
        block_units.append(" ".join(current_block))

    cleaned: list[str] = []
    seen: set[str] = set()
    for raw_unit in block_units + inline_units:
        unit = re.sub(r"\s+", " ", raw_unit).strip(' "\'')
        if sum(ch.isascii() and ch.isalpha() for ch in unit) < 12:
            continue
        norm = normalize_text(unit)
        if not norm or norm in seen:
            continue
        seen.add(norm)
        cleaned.append(unit)
    filtered: list[str] = []
    normalized_units = [(unit, normalize_text(unit)) for unit in cleaned]
    for unit, norm in normalized_units:
        if any(norm != other_norm and norm in other_norm for _, other_norm in normalized_units):
            continue
        filtered.append(unit)
    return filtered


def similarity(a: str, b: str) -> float:
    if not a or not b:
        return 0.0
    return SequenceMatcher(None, a, b).ratio()


def best_doc_match(text: str, doc_sentences: list[str]) -> tuple[int, float]:
    norm = normalize_text(text)
    best_index = -1
    best_score = 0.0
    for idx, sentence in enumerate(doc_sentences):
        score = similarity(norm, normalize_text(sentence))
        if score > best_score:
            best_index = idx
            best_score = score
    return best_index, best_score


def concat_segment_text(segments: list[Segment], start: int, end: int) -> str:
    return "".join(segment.text for segment in segments[start : end + 1]).strip()


def align_segments_to_doc(
    segments: list[Segment],
    doc_sentences: list[str],
    min_score: float = 0.34,
    max_skip: int = 3,
    max_group: int = 4,
    global_search: bool = False,
) -> tuple[set[int], dict[str, int]]:
    protected: set[int] = set()
    stats = {"matched_doc_units": 0}
    if not segments or not doc_sentences:
        return protected, stats

    cursor = 0

    for doc_unit in doc_sentences:
        best_score = 0.0
        best_start = -1
        best_end = -1
        search_start = cursor
        search_end = len(segments) - 1 if global_search else min(len(segments) - 1, cursor + max_skip)
        for start in range(search_start, search_end + 1):
            group_end_limit = min(len(segments) - 1, start + max_group - 1)
            for end in range(start, group_end_limit + 1):
                candidate = concat_segment_text(segments, start, end)
                score = similarity(normalize_text(candidate), normalize_text(doc_unit))
                if score > best_score:
                    best_score = score
                    best_start = start
                    best_end = end
        if best_score >= min_score and best_start >= 0:
            for idx in range(best_start, best_end + 1):
                protected.add(segments[idx].index)
            cursor = best_end + 1
            stats["matched_doc_units"] += 1
            if cursor >= len(segments):
                break

    return protected, stats


def detect_false_start_segments(
    segments: list[Segment],
    segment_matches: dict[int, tuple[int, float]],
) -> set[int]:
    removed: set[int] = set()

    for start_pos, seg in enumerate(segments):
        if seg.index in removed:
            continue

        doc_idx, score = segment_matches.get(seg.index, (-1, 0.0))
        if doc_idx < 0 or score < FALSE_START_MARKER_SCORE:
            continue

        for later_pos in range(start_pos + 1, min(len(segments), start_pos + 12)):
            if any(candidate.index in removed for candidate in segments[start_pos:later_pos]):
                break

            later = segments[later_pos]
            later_doc_idx, later_score = segment_matches.get(later.index, (-1, 0.0))
            gap = later.start - seg.end
            if gap > FALSE_START_MAX_GAP_SECONDS:
                break
            if gap < FALSE_START_MIN_GAP_SECONDS:
                continue
            if later_doc_idx != doc_idx or later_score < FALSE_START_MARKER_SCORE:
                continue

            earlier_candidates = [
                candidate
                for candidate in segments[start_pos:later_pos]
                if segment_matches.get(candidate.index, (-1, 0.0))[0] >= 0
            ]
            later_window = segments[later_pos : min(len(segments), later_pos + 8)]
            later_candidates = [
                candidate
                for candidate in later_window
                if segment_matches.get(candidate.index, (-1, 0.0))[0] >= 0
            ]
            if not earlier_candidates or not later_candidates:
                continue

            earlier_max_doc = max(segment_matches[candidate.index][0] for candidate in earlier_candidates)
            later_max_doc = max(segment_matches[candidate.index][0] for candidate in later_candidates)
            earlier_avg = sum(segment_matches[candidate.index][1] for candidate in earlier_candidates) / len(earlier_candidates)
            later_avg = sum(segment_matches[candidate.index][1] for candidate in later_candidates) / len(later_candidates)

            if later_max_doc >= earlier_max_doc + 2 or later_avg >= earlier_avg + 0.08:
                removed.update(candidate.index for candidate in segments[start_pos:later_pos])
                break

    return removed


def select_doc_aligned_segments(
    segments: list[Segment],
    segment_matches: dict[int, tuple[int, float]],
    blocked_segments: set[int],
) -> tuple[set[int], dict[str, int]]:
    selected: set[int] = set()
    matched_doc_indexes: set[int] = set()
    current_group: list[Segment] = []
    current_doc_idx: int | None = None

    def commit_group() -> None:
        nonlocal current_group
        if not current_group:
            return

        scores = [segment_matches[seg.index][1] for seg in current_group]
        doc_indexes = [segment_matches[seg.index][0] for seg in current_group]
        avg_score = sum(scores) / len(scores)
        max_score = max(scores)
        keep_group = (
            avg_score >= DOC_GROUP_MIN_AVG_SCORE
            or (max_score >= FALSE_START_MARKER_SCORE and avg_score >= DOC_GROUP_MIN_AVG_SCORE_WITH_ANCHOR)
            or (len(current_group) >= 2 and avg_score >= DOC_GROUP_MIN_AVG_SCORE_MULTI)
        )
        if keep_group:
            for seg in current_group:
                selected.add(seg.index)
            matched_doc_indexes.update(idx for idx in doc_indexes if idx >= 0)
        current_group = []

    for seg in segments:
        if seg.index in blocked_segments:
            commit_group()
            current_doc_idx = None
            continue

        doc_idx, _score = segment_matches.get(seg.index, (-1, 0.0))
        if doc_idx < 0:
            commit_group()
            current_doc_idx = None
            continue

        if not current_group:
            current_group = [seg]
            current_doc_idx = doc_idx
            continue

        if (
            current_doc_idx is not None
            and doc_idx >= current_doc_idx - 1
            and doc_idx <= current_doc_idx + DOC_GROUP_MAX_DOC_JUMP
            and seg.start - current_group[-1].end <= DOC_GROUP_MAX_GAP_SECONDS
        ):
            current_group.append(seg)
            current_doc_idx = max(current_doc_idx, doc_idx)
            continue

        commit_group()
        current_group = [seg]
        current_doc_idx = doc_idx

    commit_group()
    return selected, {"matched_doc_units": len(matched_doc_indexes)}


def choose_audio_stream(video_path: Path) -> int:
    probe = ffprobe_json(video_path)
    audio_indices = [s["index"] for s in probe["streams"] if s["codec_type"] == "audio"]
    if not audio_indices:
        raise RuntimeError(f"{video_path.name} has no audio stream")

    best_stream = audio_indices[0]
    best_volume = -999.0
    for stream_index in audio_indices:
        result = subprocess.run(
            [
                "ffmpeg",
                "-hide_banner",
                "-t",
                "20",
                "-i",
                str(video_path),
                "-map",
                f"0:{stream_index}",
                "-af",
                "volumedetect",
                "-f",
                "null",
                "NUL",
            ],
            text=True,
            capture_output=True,
            check=True,
        )
        match = re.search(r"mean_volume:\s*(-?\d+(?:\.\d+)?) dB", result.stderr)
        mean_volume = float(match.group(1)) if match else -999.0
        if mean_volume > best_volume:
            best_volume = mean_volume
            best_stream = stream_index
    return best_stream


def detect_silences(video_path: Path, audio_stream: int) -> list[tuple[float, float]]:
    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-i",
        str(video_path),
        "-map",
        f"0:{audio_stream}",
        "-af",
        f"silencedetect=n={SILENCE_THRESHOLD_DB}dB:d={SILENCE_MIN_DURATION}",
        "-f",
        "null",
        "NUL",
    ]
    result = subprocess.run(cmd, text=True, capture_output=True, check=True)
    silences: list[tuple[float, float]] = []
    starts: list[float] = []

    for line in result.stderr.splitlines():
        start_match = re.search(r"silence_start:\s*([0-9.]+)", line)
        if start_match:
            starts.append(float(start_match.group(1)))
            continue

        end_match = re.search(r"silence_end:\s*([0-9.]+)\s*\|\s*silence_duration:\s*([0-9.]+)", line)
        if end_match and starts:
            start = starts.pop(0)
            end = float(end_match.group(1))
            if end > start:
                silences.append((start, end))
    return silences


def extract_audio_for_transcription(video_path: Path, audio_stream: int, output_wav: Path) -> None:
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-i",
            str(video_path),
            "-map",
            f"0:{audio_stream}",
            "-ac",
            "1",
            "-ar",
            "16000",
            "-c:a",
            "pcm_s16le",
            str(output_wav),
        ],
        check=True,
    )


def get_model(model_name: str) -> WhisperModel:
    model = MODEL_CACHE.get(model_name)
    if model is None:
        model = WhisperModel(model_name, device="cpu", compute_type="int8")
        MODEL_CACHE[model_name] = model
    return model


def transcribe_audio(
    audio_path: Path,
    model_name: str,
    language: str | None = "zh",
) -> tuple[list[Segment], list[WordSpan]]:
    model = get_model(model_name)
    transcribe_kwargs = {
        "vad_filter": True,
        "beam_size": 5,
        "word_timestamps": True,
        "condition_on_previous_text": False,
        "temperature": 0.0,
    }
    if language:
        transcribe_kwargs["language"] = language
    transcribed, _ = model.transcribe(str(audio_path), **transcribe_kwargs)

    segments: list[Segment] = []
    words: list[WordSpan] = []
    for raw_segment in transcribed:
        text = (raw_segment.text or "").strip()
        segment_words: list[tuple[float, float, str]] = []
        for raw_word in raw_segment.words or []:
            if raw_word.start is None or raw_word.end is None:
                continue
            token = (raw_word.word or "").strip()
            if not token:
                continue
            segment_words.append((float(raw_word.start), float(raw_word.end), token))

        if not text and not segment_words:
            continue

        segment_index = len(segments)
        segments.append(
            Segment(
                start=float(raw_segment.start),
                end=float(raw_segment.end),
                text=text,
                source="speech",
                index=segment_index,
            )
        )

        if segment_words:
            for start, end, token in segment_words:
                words.append(WordSpan(start=start, end=end, text=token, segment_index=segment_index))
        else:
            words.append(
                WordSpan(
                    start=float(raw_segment.start),
                    end=float(raw_segment.end),
                    text=text,
                    segment_index=segment_index,
                )
            )

    return segments, words


def identify_segments_to_remove(
    segments: list[Segment],
    doc_sentences: list[str],
    protected_segments: set[int],
) -> tuple[set[int], dict[str, int]]:
    removed: set[int] = set()
    stats = {"repeat_segments": 0, "filler_segments": 0}
    recent_kept: list[tuple[float, str, int, float]] = []

    for seg in segments:
        norm = normalize_text(seg.text)
        doc_idx, doc_score = best_doc_match(seg.text, doc_sentences)

        if doc_score < 0.30 and norm in FILLER_NORMALIZED:
            removed.add(seg.index)
            stats["filler_segments"] += 1
            continue

        if seg.index in protected_segments:
            recent_kept.append((seg.end, norm, doc_idx, doc_score))
            continue

        is_repeat = False
        for prev_end, prev_text, prev_doc_idx, prev_doc_score in recent_kept[-4:]:
            if seg.start - prev_end > 18:
                continue
            if len(norm) >= MIN_REPEAT_TEXT_LEN and similarity(norm, prev_text) >= REPEAT_SIMILARITY:
                is_repeat = True
                break
            if (
                len(norm) >= MIN_REPEAT_TEXT_LEN
                and min(len(norm), len(prev_text)) >= MIN_REPEAT_TEXT_LEN
                and (norm in prev_text or prev_text in norm)
            ):
                is_repeat = True
                break
            if (
                doc_idx >= 0
                and prev_doc_idx == doc_idx
                and min(doc_score, prev_doc_score) >= 0.60
                and seg.start - prev_end < 20
            ):
                is_repeat = True
                break

        if is_repeat:
            removed.add(seg.index)
            stats["repeat_segments"] += 1
            continue

        recent_kept.append((seg.end, norm, doc_idx, doc_score))

    return removed, stats


def prune_protected_segments(
    segments: list[Segment],
    segment_matches: dict[int, tuple[int, float]],
    protected_segments: set[int],
) -> tuple[set[int], dict[str, int]]:
    if not protected_segments:
        return set(), {"repeat_segments": 0, "false_start_segments": 0}

    kept = set(protected_segments)
    stats = {"repeat_segments": 0, "false_start_segments": 0}
    ordered = [seg for seg in segments if seg.index in protected_segments]
    previous_kept: Segment | None = None

    for seg in ordered:
        if previous_kept is None:
            previous_kept = seg
            continue

        if previous_kept.index not in kept:
            previous_kept = seg
            continue

        previous_doc_idx, previous_score = segment_matches.get(previous_kept.index, (-1, 0.0))
        doc_idx, score = segment_matches.get(seg.index, (-1, 0.0))
        if doc_idx < 0 or doc_idx != previous_doc_idx:
            previous_kept = seg
            continue

        gap = max(0.0, seg.start - previous_kept.end)
        if gap > PROTECTED_REPEAT_MAX_GAP_SECONDS:
            previous_kept = seg
            continue

        previous_norm = normalize_text(previous_kept.text)
        norm = normalize_text(seg.text)
        if not previous_norm or not norm:
            previous_kept = seg
            continue

        if (
            min(len(previous_norm), len(norm)) >= 6
            and (
                previous_norm == norm
                or
                similarity(previous_norm, norm) >= REPEAT_SIMILARITY
                or previous_norm in norm
                or norm in previous_norm
            )
        ):
            kept.discard(seg.index)
            stats["repeat_segments"] += 1
            continue

        if (
            gap <= SHORT_FALSE_START_MAX_GAP_SECONDS
            and score >= previous_score + PROTECTED_FALSE_START_MIN_SCORE_GAIN
            and len(previous_norm) >= 4
            and len(norm) >= 6
            and len(previous_norm) <= len(norm) * PROTECTED_FALSE_START_MAX_LEN_RATIO
            and similarity(previous_norm, norm) >= 0.35
        ):
            kept.discard(previous_kept.index)
            stats["false_start_segments"] += 1
            previous_kept = seg
            continue

        previous_kept = seg

    recent_kept: list[tuple[Segment, str, int, float]] = []
    for seg in ordered:
        if seg.index not in kept:
            continue

        norm = normalize_text(seg.text)
        doc_idx, score = segment_matches.get(seg.index, (-1, 0.0))
        if not norm:
            continue

        removed_current = False
        for previous_seg, previous_norm, previous_doc_idx, previous_score in reversed(recent_kept[-6:]):
            if previous_seg.index not in kept:
                continue
            gap = max(0.0, seg.start - previous_seg.end)
            if gap > PROTECTED_REPEAT_LOOKBACK_SECONDS:
                continue

            similar_text = (
                min(len(previous_norm), len(norm)) >= 6
                and (
                    previous_norm == norm
                    or similarity(previous_norm, norm) >= 0.72
                    or previous_norm in norm
                    or norm in previous_norm
                )
            )
            if not similar_text:
                continue

            prefer_current = (
                score >= previous_score + 0.05
                or len(norm) >= int(len(previous_norm) * 1.15)
                or (
                    doc_idx >= 0
                    and previous_doc_idx == doc_idx
                    and score >= previous_score
                    and gap <= 4.0
                )
            )
            if prefer_current:
                kept.discard(previous_seg.index)
                stats["repeat_segments"] += 1
            else:
                kept.discard(seg.index)
                stats["repeat_segments"] += 1
                removed_current = True
            break

        if not removed_current:
            recent_kept.append((seg, norm, doc_idx, score))

    return kept, stats


def build_cut_ranges_from_silence(
    silences: list[tuple[float, float]],
    total_duration: float,
) -> list[CutRange]:
    cuts: list[CutRange] = []
    for start, end in silences:
        duration = end - start
        if duration <= LONG_PAUSE_SECONDS:
            continue
        cut_start = max(0.0, start + PAUSE_EDGE_KEEP)
        cut_end = min(total_duration, end - PAUSE_EDGE_KEEP)
        if cut_end - cut_start >= 0.25:
            cuts.append(CutRange(cut_start, cut_end, "long_pause"))
    return cuts


def trim_words_for_intra_segment_restart(segment_words: list[WordSpan]) -> list[WordSpan]:
    if len(segment_words) < INTRA_SEGMENT_RESTART_MIN_PREFIX_TOKENS * 2:
        return segment_words

    normalized_words = [normalize_text(word.text) for word in segment_words]
    best_restart_index: int | None = None
    best_prefix_tokens = 0

    for later_start in range(1, len(segment_words) - INTRA_SEGMENT_RESTART_MIN_PREFIX_TOKENS + 1):
        max_prefix_tokens = min(
            INTRA_SEGMENT_RESTART_MAX_PREFIX_TOKENS,
            later_start,
            len(segment_words) - later_start,
        )
        for prefix_tokens in range(max_prefix_tokens, INTRA_SEGMENT_RESTART_MIN_PREFIX_TOKENS - 1, -1):
            prefix_text = "".join(normalized_words[:prefix_tokens])
            later_text = "".join(normalized_words[later_start : later_start + prefix_tokens])
            if min(len(prefix_text), len(later_text)) < 3:
                continue
            if not (
                prefix_text == later_text
                or similarity(prefix_text, later_text) >= 0.82
                or prefix_text in later_text
                or later_text in prefix_text
            ):
                continue

            prefix_end = segment_words[prefix_tokens - 1].end
            if segment_words[later_start].start - prefix_end < INTRA_SEGMENT_RESTART_MIN_GAP_SECONDS:
                continue
            min_required_extension = max(INTRA_SEGMENT_RESTART_MIN_EXTENSION_TOKENS, prefix_tokens)
            if len(segment_words) - later_start < prefix_tokens + min_required_extension:
                continue

            if prefix_tokens > best_prefix_tokens:
                best_restart_index = later_start
                best_prefix_tokens = prefix_tokens
            break

    if best_restart_index is None:
        return segment_words
    return segment_words[best_restart_index:]


def build_keep_segments_from_words(
    words: list[WordSpan],
    kept_segment_indexes: set[int],
    total_duration: float,
    fallback_to_all: bool = True,
) -> list[Segment]:
    words_by_segment: dict[int, list[WordSpan]] = {}
    for word in words:
        if word.segment_index in kept_segment_indexes:
            words_by_segment.setdefault(word.segment_index, []).append(word)

    kept_words: list[WordSpan] = []
    for segment_index in sorted(words_by_segment):
        segment_words = sorted(words_by_segment[segment_index], key=lambda word: (word.start, word.end))
        kept_words.extend(trim_words_for_intra_segment_restart(segment_words))

    if not kept_words:
        if not fallback_to_all:
            return []
        kept_words = list(words)
    if not kept_words:
        return [Segment(0.0, total_duration, "", source="fallback_full")]

    kept_words.sort(key=lambda word: (word.start, word.end))
    keep_segments: list[Segment] = []
    current_start = max(0.0, kept_words[0].start - WORD_PAD_START)
    current_end = kept_words[0].end

    for word in kept_words[1:]:
        gap = word.start - current_end
        if gap >= WORD_GAP_SPLIT:
            keep_segments.append(
                Segment(
                    current_start,
                    min(total_duration, current_end + WORD_PAD_END),
                    "",
                    source="word_keep",
                )
            )
            current_start = max(0.0, word.start - WORD_PAD_START)
            current_end = word.end
        else:
            current_end = max(current_end, word.end)

    keep_segments.append(
        Segment(
            current_start,
            min(total_duration, current_end + WORD_PAD_END),
            "",
            source="word_keep",
        )
    )
    return [seg for seg in keep_segments if seg.duration >= MIN_KEEP_DURATION]


def find_english_keep_segments(
    english_segments: list[Segment],
    english_words: list[WordSpan],
    english_doc_units: list[str],
    total_duration: float,
) -> tuple[list[Segment], dict[str, int]]:
    if not english_segments or not english_doc_units:
        return [], {"matched_doc_units": 0}

    protected_segments, stats = align_segments_to_doc(
        english_segments,
        english_doc_units,
        min_score=ENGLISH_DOC_MATCH_SIMILARITY,
        max_group=6,
        global_search=True,
    )
    keep_segments = build_keep_segments_from_words(
        english_words,
        protected_segments,
        total_duration,
        fallback_to_all=False,
    )
    if not keep_segments and protected_segments:
        keep_segments = [
            Segment(
                max(0.0, seg.start - WORD_PAD_START),
                min(total_duration, seg.end + WORD_PAD_END),
                seg.text,
                source="english_doc",
            )
            for seg in english_segments
            if seg.index in protected_segments
        ]
    if not keep_segments:
        return [], stats
    return merge_keep_segments(keep_segments, total_duration), stats


def split_keep_segments_on_silence(
    keep_segments: list[Segment],
    silence_cuts: list[CutRange],
    total_duration: float,
) -> list[Segment]:
    if not keep_segments or not silence_cuts:
        return keep_segments

    split_segments: list[Segment] = []
    for keep in keep_segments:
        cursor = keep.start
        overlapping = [cut for cut in silence_cuts if cut.start < keep.end and cut.end > keep.start]
        if not overlapping:
            split_segments.append(keep)
            continue

        for cut in overlapping:
            cut_start = max(keep.start, cut.start)
            cut_end = min(keep.end, cut.end)
            if cut_end <= cut_start:
                continue
            if cut_start - cursor >= MIN_KEEP_DURATION:
                split_segments.append(Segment(cursor, cut_start, "", source="split_keep"))
            cursor = max(cursor, cut_end)

        if keep.end - cursor >= MIN_KEEP_DURATION:
            split_segments.append(Segment(cursor, min(total_duration, keep.end), "", source="split_keep"))

    return split_segments


def merge_keep_segments(segments: list[Segment], total_duration: float) -> list[Segment]:
    if not segments:
        return [Segment(0.0, total_duration, "", source="fallback_full")]

    segments.sort(key=lambda seg: seg.start)
    merged: list[Segment] = [segments[0]]
    for seg in segments[1:]:
        if seg.start <= merged[-1].end + 0.05:
            merged[-1].end = max(merged[-1].end, seg.end)
        else:
            merged.append(seg)
    return [seg for seg in merged if seg.duration >= MIN_KEEP_DURATION]


def apply_keep_refinements(video_stem: str, segments: list[Segment], total_duration: float) -> list[Segment]:
    refinements = KEEP_RANGE_REFINEMENTS.get(video_stem, [])
    if not refinements:
        return segments

    refined: list[Segment] = []
    for seg in segments:
        start = seg.start
        end = seg.end
        for window_start, window_end, new_start, new_end in refinements:
            if end <= window_start or start >= window_end:
                continue
            if new_start is not None:
                start = max(start, new_start)
            if new_end is not None:
                end = min(end, new_end)
        if end - start >= MIN_KEEP_DURATION:
            refined.append(Segment(start, min(total_duration, end), seg.text, seg.source, seg.index))

    return merge_keep_segments(refined, total_duration)


def build_filter_complex(segments: list[Segment], audio_stream: int, playback_speed: float) -> str:
    parts: list[str] = []
    concat_inputs: list[str] = []
    for idx, seg in enumerate(segments):
        v_label = f"v{idx}"
        a_label = f"a{idx}"
        parts.append(f"[0:v]trim=start={seg.start:.3f}:end={seg.end:.3f},setpts=PTS-STARTPTS[{v_label}]")
        parts.append(f"[0:{audio_stream}]atrim=start={seg.start:.3f}:end={seg.end:.3f},asetpts=PTS-STARTPTS[{a_label}]")
        concat_inputs.extend([f"[{v_label}]", f"[{a_label}]"])
    parts.append("".join(concat_inputs) + f"concat=n={len(segments)}:v=1:a=1[vcat][acat]")
    parts.append(f"[vcat]setpts=PTS/{playback_speed:.6f}[vout]")
    parts.append(
        f"[acat]atempo={playback_speed:.6f},highpass=f=80,lowpass=f=11000,dynaudnorm=f=200:g=9[aout]"
    )
    return ";".join(parts)


def render_video(
    input_path: Path,
    output_path: Path,
    segments: list[Segment],
    audio_stream: int,
    rotate_value: str | None,
    playback_speed: float,
) -> None:
    filter_complex = build_filter_complex(segments, audio_stream, playback_speed)
    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        str(input_path),
        "-filter_complex",
        filter_complex,
        "-map",
        "[vout]",
        "-map",
        "[aout]",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "18",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-b:a",
        "192k",
        "-movflags",
        "+faststart",
    ]
    if rotate_value and rotate_value not in {"0", "0.0"}:
        cmd += ["-metadata:s:v:0", f"rotate={rotate_value}"]
    cmd.append(str(output_path))
    subprocess.run(cmd, check=True)


def collect_output_versions(target_dir: Path, output_ids: list[str]) -> dict[int, list[Path]]:
    patterns = [re.compile(rf"^{re.escape(output_id)}_edited_v(\d+)$", re.IGNORECASE) for output_id in output_ids]
    versions: dict[int, list[Path]] = {}
    for path in target_dir.iterdir():
        if not path.is_file():
            continue
        if path.suffix.lower() not in {".mp4", *TIMELINE_EXTENSIONS}:
            continue
        match = None
        for pattern in patterns:
            match = pattern.match(path.stem)
            if match is not None:
                break
        if match is None:
            continue
        version = int(match.group(1))
        versions.setdefault(version, []).append(path)
    return versions


def resolve_output_version(target_dir: Path, output_ids: list[str], forced_version: int | None = None) -> int:
    existing_versions = collect_output_versions(target_dir, output_ids)
    latest_version = max(existing_versions, default=0)

    if forced_version is not None:
        for path in existing_versions.get(forced_version, []):
            path.unlink()
        return forced_version

    if latest_version > 0:
        for path in existing_versions[latest_version]:
            path.unlink()
    return latest_version + 1


def frame_count_at_rate(seconds: float, rate: float) -> int:
    return int(round(seconds * rate))


def floor_frame_count_at_rate(seconds: float, rate: float) -> int:
    return int(math.floor(max(0.0, seconds) * rate + 1e-9))


def ceil_frame_count_at_rate(seconds: float, rate: float) -> int:
    return int(math.ceil(max(0.0, seconds) * rate - 1e-9))


def edl_timebase(frame_rate: float) -> int:
    for known_rate, timebase in [
        (23.976, 24),
        (24.0, 24),
        (25.0, 25),
        (29.97, 30),
        (30.0, 30),
        (50.0, 25),
        (59.94, 30),
        (60.0, 30),
    ]:
        if abs(frame_rate - known_rate) < 0.05:
            return timebase
    if frame_rate > 30.0:
        return max(1, int(round(frame_rate / 2.0)))
    return max(1, int(round(frame_rate)))


def frames_to_edl_timecode(frame_count: int, timebase: int) -> str:
    total_frames = max(0, frame_count)
    hours, remainder = divmod(total_frames, timebase * 3600)
    minutes, remainder = divmod(remainder, timebase * 60)
    seconds, frames = divmod(remainder, timebase)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}:{frames:02d}"


def edl_timecode_to_frames(timecode: str, timebase: int) -> int:
    hours, minutes, seconds, frames = (int(part) for part in timecode.split(":"))
    return (((hours * 60) + minutes) * 60 + seconds) * timebase + frames


def resolve_source_start_timecode(probe: dict) -> str:
    candidate_keys = ("timecode", "com.apple.quicktime.timecode")
    format_tags = probe.get("format", {}).get("tags", {})
    for key in candidate_keys:
        value = format_tags.get(key)
        if value:
            return value
    for stream in probe.get("streams", []):
        tags = stream.get("tags", {})
        for key in candidate_keys:
            value = tags.get(key)
            if value:
                return value
    return "01:00:00:00"


def make_edl_reel_name(source_video: Path) -> str:
    reel_name = source_video.stem.upper()
    return (reel_name or "SOURCE")[:8]


def make_pathurl(path: Path) -> str:
    return path.resolve().as_uri()


def make_xml_pathurl(path: Path) -> str:
    return str(path.resolve()).replace("\\", "/")


def parse_frame_rate(raw_value: str | None) -> float:
    if not raw_value or raw_value == "0/0":
        return FPS
    if "/" in raw_value:
        numerator, denominator = raw_value.split("/", 1)
        if float(denominator) == 0:
            return FPS
        return float(numerator) / float(denominator)
    return float(raw_value)


def remove_conflicting_timeline_outputs(target_dir: Path, output_stem: str, keep_suffix: str) -> None:
    for extension in TIMELINE_EXTENSIONS:
        if extension == keep_suffix:
            continue
        path = target_dir / f"{output_stem}{extension}"
        if path.is_file():
            path.unlink()


def remove_unrequested_timeline_outputs(target_dir: Path, output_stem: str, requested_formats: list[str]) -> None:
    requested_suffixes = {f".{timeline_format}" for timeline_format in requested_formats}
    for extension in TIMELINE_EXTENSIONS:
        if extension in requested_suffixes:
            continue
        path = target_dir / f"{output_stem}{extension}"
        if path.is_file():
            path.unlink()


def normalize_timeline_formats(raw_value: str) -> list[str]:
    formats: list[str] = []
    seen: set[str] = set()
    for item in raw_value.split(","):
        timeline_format = item.strip().lower()
        if not timeline_format:
            continue
        if timeline_format not in SUPPORTED_TIMELINE_FORMATS:
            raise ValueError(f"Unsupported timeline format: {timeline_format}")
        if timeline_format not in seen:
            seen.add(timeline_format)
            formats.append(timeline_format)
    if not formats:
        raise ValueError("At least one timeline format must be specified")
    return formats


def rational_time(value: int, rate: float) -> dict:
    return {
        "OTIO_SCHEMA": "RationalTime.1",
        "rate": rate,
        "value": value,
    }


def time_range(start_frames: int, duration_frames: int, rate: float) -> dict:
    return {
        "OTIO_SCHEMA": "TimeRange.1",
        "duration": rational_time(duration_frames, rate),
        "start_time": rational_time(start_frames, rate),
    }


def make_otio_effect(playback_speed: float) -> list[dict]:
    if abs(playback_speed - 1.0) < 1e-6:
        return []
    return [
        {
            "OTIO_SCHEMA": "LinearTimeWarp.1",
            "effect_name": "LinearTimeWarp",
            "metadata": {},
            "name": f"Speed {playback_speed:.3f}x",
            "time_scalar": playback_speed,
        }
    ]


def make_otio_clip(
    clip_name: str,
    source_video: Path,
    source_duration: float,
    segment: Segment,
    frame_rate: float,
    playback_speed: float,
) -> dict:
    presentation_duration_frames = frame_count_at_rate(segment.duration / playback_speed, frame_rate)
    source_start_frames = frame_count_at_rate(segment.start, frame_rate)
    source_duration_frames = frame_count_at_rate(source_duration, frame_rate)
    media_reference = {
        "OTIO_SCHEMA": "ExternalReference.1",
        "available_range": time_range(0, source_duration_frames, frame_rate),
        "metadata": {},
        "name": source_video.name,
        "target_url": make_pathurl(source_video),
    }
    return {
        "OTIO_SCHEMA": "Clip.1",
        "effects": make_otio_effect(playback_speed),
        "markers": [],
        "media_reference": media_reference,
        "metadata": {},
        "name": clip_name,
        "source_range": time_range(source_start_frames, presentation_duration_frames, frame_rate),
    }


def xmeml_rate(frame_rate: float) -> tuple[str, str]:
    rounded = int(round(frame_rate))
    ntsc_rate = rounded * 1000 / 1001
    ntsc = abs(frame_rate - ntsc_rate) < 0.01 and rounded in {24, 30, 60}
    return str(rounded), "TRUE" if ntsc else "FALSE"


def append_rate(parent: ET.Element, frame_rate: float) -> ET.Element:
    rate = ET.SubElement(parent, "rate")
    timebase, ntsc = xmeml_rate(frame_rate)
    ET.SubElement(rate, "timebase").text = timebase
    ET.SubElement(rate, "ntsc").text = ntsc
    return rate


def normalize_audio_depth(bits_per_sample: int | None) -> int:
    if bits_per_sample in {8, 16}:
        return bits_per_sample
    return 16


def append_audio_samplecharacteristics(parent: ET.Element, sample_rate: int, bits_per_sample: int) -> None:
    ET.SubElement(parent, "depth").text = str(normalize_audio_depth(bits_per_sample))
    ET.SubElement(parent, "samplerate").text = str(sample_rate)


def append_audio_outputs(parent: ET.Element, channel_count: int) -> None:
    outputs = ET.SubElement(parent, "outputs")
    group = ET.SubElement(outputs, "group")
    ET.SubElement(group, "index").text = "1"
    ET.SubElement(group, "numchannels").text = str(channel_count)
    ET.SubElement(group, "downmix").text = "0"
    for channel_index in range(1, channel_count + 1):
        channel = ET.SubElement(group, "channel")
        ET.SubElement(channel, "index").text = str(channel_index)


def append_audio_description(parent: ET.Element, channel_count: int) -> None:
    ET.SubElement(parent, "channelcount").text = str(channel_count)
    ET.SubElement(parent, "channeldescription").text = "mono" if channel_count == 1 else "stereo"
    ET.SubElement(parent, "layout").text = "mono" if channel_count == 1 else "stereo"

    labels = ["discrete"] if channel_count == 1 else ["left", "right"]
    if channel_count > 2:
        labels.extend(["discrete"] * (channel_count - 2))

    for channel_index in range(channel_count):
        audio_channel = ET.SubElement(parent, "audiochannel")
        ET.SubElement(audio_channel, "channellabel").text = labels[channel_index]
        ET.SubElement(audio_channel, "sourcechannel").text = str(channel_index + 1)


def append_sourcetrack(parent: ET.Element, media_type: str, track_index: int) -> None:
    sourcetrack = ET.SubElement(parent, "sourcetrack")
    ET.SubElement(sourcetrack, "mediatype").text = media_type
    ET.SubElement(sourcetrack, "trackindex").text = str(track_index)


def append_link_refs(parent: ET.Element, clip_ids: list[str]) -> None:
    for clip_id in clip_ids:
        link = ET.SubElement(parent, "link")
        ET.SubElement(link, "linkclipref").text = clip_id


def append_speed_filter(clip: ET.Element, playback_speed: float, media_type: str) -> None:
    if abs(playback_speed - 1.0) < 1e-6:
        return

    speed_value = f"{playback_speed * 100:.6f}".rstrip("0").rstrip(".")
    filter_el = ET.SubElement(clip, "filter")
    ET.SubElement(filter_el, "enabled").text = "TRUE"
    effect = ET.SubElement(filter_el, "effect")
    ET.SubElement(effect, "name").text = "Time Remap"
    ET.SubElement(effect, "effectid").text = "timeremap"
    ET.SubElement(effect, "effectcategory").text = "motion"
    ET.SubElement(effect, "effecttype").text = "motion"
    ET.SubElement(effect, "mediatype").text = media_type

    for parameter_id, value, value_min, value_max in [
        ("variablespeed", "0", "0", "1"),
        ("speed", speed_value, "-10000", "10000"),
        ("reverse", "0", "0", "1"),
        ("frameblending", "0", "0", "1"),
    ]:
        parameter = ET.SubElement(effect, "parameter")
        ET.SubElement(parameter, "parameterid").text = parameter_id
        ET.SubElement(parameter, "name").text = parameter_id
        ET.SubElement(parameter, "valuemin").text = value_min
        ET.SubElement(parameter, "valuemax").text = value_max
        ET.SubElement(parameter, "value").text = value


def write_xmeml(
    xml_path: Path,
    source_video: Path,
    sequence_name: str,
    source_duration: float,
    keep_segments: list[Segment],
    frame_rate: float,
    width: int,
    height: int,
    audio_sample_rate: int,
    audio_channel_count: int,
    audio_bits_per_sample: int,
) -> None:
    sequence_duration = sum(frame_count_at_rate(seg.duration, frame_rate) for seg in keep_segments)
    root = ET.Element("xmeml", version="5")
    sequence = ET.SubElement(root, "sequence", id="sequence-1")
    ET.SubElement(sequence, "name").text = sequence_name
    ET.SubElement(sequence, "duration").text = str(sequence_duration)
    append_rate(sequence, frame_rate)

    media = ET.SubElement(sequence, "media")
    video = ET.SubElement(media, "video")
    format_el = ET.SubElement(video, "format")
    sample = ET.SubElement(format_el, "samplecharacteristics")
    append_rate(sample, frame_rate)
    ET.SubElement(sample, "width").text = str(width)
    ET.SubElement(sample, "height").text = str(height)
    ET.SubElement(sample, "pixelaspectratio").text = "square"
    ET.SubElement(sample, "fielddominance").text = "none"
    track = ET.SubElement(video, "track")

    source_file = ET.Element("file", id="file-1")
    ET.SubElement(source_file, "name").text = source_video.name
    append_rate(source_file, frame_rate)
    ET.SubElement(source_file, "duration").text = str(frame_count_at_rate(source_duration, frame_rate))
    ET.SubElement(source_file, "pathurl").text = make_xml_pathurl(source_video)
    src_media = ET.SubElement(source_file, "media")
    src_video = ET.SubElement(src_media, "video")
    src_video_sample = ET.SubElement(src_video, "samplecharacteristics")
    append_rate(src_video_sample, frame_rate)
    ET.SubElement(src_video_sample, "width").text = str(width)
    ET.SubElement(src_video_sample, "height").text = str(height)
    ET.SubElement(src_video_sample, "pixelaspectratio").text = "square"
    ET.SubElement(src_video_sample, "fielddominance").text = "none"
    src_audio = ET.SubElement(src_media, "audio")
    ET.SubElement(src_audio, "duration").text = str(frame_count_at_rate(source_duration, frame_rate))
    append_audio_description(src_audio, audio_channel_count)
    src_audio_sample = ET.SubElement(src_audio, "samplecharacteristics")
    append_audio_samplecharacteristics(src_audio_sample, audio_sample_rate, audio_bits_per_sample)

    timeline_start = 0
    for idx, seg in enumerate(keep_segments, start=1):
        video_clip_id = f"clipitem-{idx}"
        audio_clip_id = f"audioclipitem-{idx}"
        clip = ET.SubElement(track, "clipitem", id=video_clip_id)
        ET.SubElement(clip, "name").text = source_video.stem
        ET.SubElement(clip, "enabled").text = "TRUE"
        ET.SubElement(clip, "duration").text = str(frame_count_at_rate(source_duration, frame_rate))
        ET.SubElement(clip, "start").text = str(timeline_start)
        segment_frames = frame_count_at_rate(seg.duration, frame_rate)
        ET.SubElement(clip, "end").text = str(timeline_start + segment_frames)
        ET.SubElement(clip, "in").text = str(frame_count_at_rate(seg.start, frame_rate))
        ET.SubElement(clip, "out").text = str(frame_count_at_rate(seg.end, frame_rate))
        append_rate(clip, frame_rate)
        append_link_refs(clip, [video_clip_id, audio_clip_id])
        clip.append(ET.fromstring(ET.tostring(source_file, encoding="unicode")))
        append_sourcetrack(clip, "video", 1)
        timeline_start += segment_frames

    audio = ET.SubElement(media, "audio")
    audio_format = ET.SubElement(audio, "format")
    audio_sample = ET.SubElement(audio_format, "samplecharacteristics")
    append_audio_samplecharacteristics(audio_sample, audio_sample_rate, audio_bits_per_sample)
    append_audio_outputs(audio, audio_channel_count)
    audio_track = ET.SubElement(audio, "track")
    timeline_start = 0
    for idx, seg in enumerate(keep_segments, start=1):
        audio_clip = ET.SubElement(audio_track, "clipitem", id=f"audioclipitem-{idx}")
        ET.SubElement(audio_clip, "name").text = source_video.stem
        ET.SubElement(audio_clip, "enabled").text = "TRUE"
        ET.SubElement(audio_clip, "duration").text = str(frame_count_at_rate(source_duration, frame_rate))
        ET.SubElement(audio_clip, "start").text = str(timeline_start)
        segment_frames = frame_count_at_rate(seg.duration, frame_rate)
        ET.SubElement(audio_clip, "end").text = str(timeline_start + segment_frames)
        ET.SubElement(audio_clip, "in").text = str(frame_count_at_rate(seg.start, frame_rate))
        ET.SubElement(audio_clip, "out").text = str(frame_count_at_rate(seg.end, frame_rate))
        append_rate(audio_clip, frame_rate)
        audio_clip.append(ET.fromstring(ET.tostring(source_file, encoding="unicode")))
        append_sourcetrack(audio_clip, "audio", 1)
        timeline_start += segment_frames

    tree = ET.ElementTree(root)
    ET.indent(tree, space="  ")
    tree.write(xml_path, encoding="utf-8", xml_declaration=True)


def write_edl(
    edl_path: Path,
    source_video: Path,
    sequence_name: str,
    keep_segments: list[Segment],
    source_duration: float,
    frame_rate: float,
    playback_speed: float,
    source_start_timecode: str,
) -> None:
    if abs(playback_speed - 1.0) > 1e-6:
        raise ValueError("EDL export currently supports only 1.0x playback speed")

    timebase = edl_timebase(frame_rate)
    reel_name = make_edl_reel_name(source_video)
    source_path = str(source_video.resolve()).replace("\\", "/")
    source_start_frames = edl_timecode_to_frames(source_start_timecode, timebase)
    record_start_frames = edl_timecode_to_frames("01:00:00:00", timebase)
    source_total_frames = ceil_frame_count_at_rate(source_duration, timebase)
    start_handle_frames = ceil_frame_count_at_rate(EDL_START_HANDLE_SECONDS, timebase)
    end_handle_frames = ceil_frame_count_at_rate(EDL_END_HANDLE_SECONDS, timebase)
    lines = [f"TITLE: {sequence_name}", "FCM: NON-DROP FRAME", ""]

    timeline_start = 0
    for idx, seg in enumerate(keep_segments, start=1):
        source_in = source_start_frames + max(0, floor_frame_count_at_rate(seg.start, timebase) - start_handle_frames)
        source_out = min(
            source_start_frames + source_total_frames,
            source_start_frames + ceil_frame_count_at_rate(seg.end, timebase) + end_handle_frames,
        )
        duration_frames = max(1, source_out - source_in)
        source_out = source_in + duration_frames
        record_in = record_start_frames + timeline_start
        record_out = record_in + duration_frames

        lines.append(
            f"{idx:03d}  {reel_name:<8}  AA/V  C        "
            f"{frames_to_edl_timecode(source_in, timebase)} "
            f"{frames_to_edl_timecode(source_out, timebase)} "
            f"{frames_to_edl_timecode(record_in, timebase)} "
            f"{frames_to_edl_timecode(record_out, timebase)}"
        )
        lines.append(f"* FROM CLIP NAME: {source_video.name}")
        lines.append(f"* SOURCE FILE: {source_video.name}")
        lines.append(f"* SOURCE PATH: {source_path}")
        lines.append("")
        timeline_start += duration_frames

    edl_path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")


def write_otio(
    otio_path: Path,
    source_video: Path,
    sequence_name: str,
    source_duration: float,
    keep_segments: list[Segment],
    frame_rate: float,
    playback_speed: float,
) -> None:
    clip_name = source_video.stem
    video_track = {
        "OTIO_SCHEMA": "Track.1",
        "children": [
            make_otio_clip(clip_name, source_video, source_duration, seg, frame_rate, playback_speed)
            for seg in keep_segments
        ],
        "effects": [],
        "kind": "Video",
        "markers": [],
        "metadata": {},
        "name": "V1",
        "source_range": None,
    }
    audio_track = {
        "OTIO_SCHEMA": "Track.1",
        "children": [
            make_otio_clip(clip_name, source_video, source_duration, seg, frame_rate, playback_speed)
            for seg in keep_segments
        ],
        "effects": [],
        "kind": "Audio",
        "markers": [],
        "metadata": {},
        "name": "A1",
        "source_range": None,
    }
    payload = {
        "OTIO_SCHEMA": "Timeline.1",
        "global_start_time": rational_time(0, frame_rate),
        "metadata": {},
        "name": sequence_name,
        "tracks": {
            "OTIO_SCHEMA": "Stack.1",
            "children": [video_track, audio_track],
            "effects": [],
            "markers": [],
            "metadata": {},
            "name": "tracks",
            "source_range": None,
        },
    }
    otio_path.write_text(json.dumps(payload, ensure_ascii=False, indent=4), encoding="utf-8")


def write_aaf(
    aaf_path: Path,
    source_video: Path,
    sequence_name: str,
    keep_segments: list[Segment],
    media_metadata: dict,
) -> None:
    import aaf2
    from aaf2 import ama

    if aaf_path.exists():
        aaf_path.unlink()

    with aaf2.open(aaf_path, "w") as aaf_file:
        master_mob, _, _ = ama.create_media_link(aaf_file, str(source_video), media_metadata)

        composition = aaf_file.create.CompositionMob()
        composition.name = sequence_name
        composition.usage = "Usage_TopLevel"
        aaf_file.content.mobs.append(composition)

        picture_slot = next((slot for slot in master_mob.slots if slot.media_kind == "Picture"), None)
        sound_slots = [slot for slot in master_mob.slots if slot.media_kind == "Sound"]

        if picture_slot is not None:
            video_track = composition.create_picture_slot(edit_rate=picture_slot.edit_rate)
            video_track.name = "V1"
            for segment in keep_segments:
                start = frame_count_at_rate(segment.start, float(picture_slot.edit_rate))
                duration = frame_count_at_rate(segment.duration, float(picture_slot.edit_rate))
                clip = master_mob.create_source_clip(
                    slot_id=picture_slot.slot_id,
                    start=start,
                    length=duration,
                    media_kind="picture",
                )
                video_track.segment.components.append(clip)

        for channel_index, sound_slot in enumerate(sound_slots, start=1):
            audio_track = composition.create_sound_slot(edit_rate=sound_slot.edit_rate)
            audio_track.name = f"A{channel_index}"
            audio_track["PhysicalTrackNumber"].value = channel_index
            for segment in keep_segments:
                start = frame_count_at_rate(segment.start, float(sound_slot.edit_rate))
                duration = frame_count_at_rate(segment.duration, float(sound_slot.edit_rate))
                clip = master_mob.create_source_clip(
                    slot_id=sound_slot.slot_id,
                    start=start,
                    length=duration,
                    media_kind="sound",
                )
                audio_track.segment.components.append(clip)


def process_one(
    video_path: Path,
    doc_path: Path,
    target_dir: Path,
    model_name: str,
    forced_version: int | None,
    playback_speed: float,
    legacy_output_ids: list[str],
    timeline_formats: list[str],
) -> dict:
    print(f"\n=== Processing {video_path.name} ===", flush=True)
    doc_text = read_doc_text(doc_path)
    doc_sentences = split_doc_sentences(doc_text)
    english_doc_units = extract_english_doc_units(doc_text)

    probe = ffprobe_json(video_path)
    total_duration = float(probe["format"]["duration"])
    video_stream = next(stream for stream in probe["streams"] if stream["codec_type"] == "video")
    width = int(video_stream["width"])
    height = int(video_stream["height"])
    frame_rate = parse_frame_rate(video_stream.get("r_frame_rate"))
    source_start_timecode = resolve_source_start_timecode(probe)
    rotate_value = video_stream.get("tags", {}).get("rotate")

    audio_stream = choose_audio_stream(video_path)
    audio_stream_info = next(
        stream for stream in probe["streams"] if stream["codec_type"] == "audio" and stream["index"] == audio_stream
    )
    audio_sample_rate = int(audio_stream_info.get("sample_rate") or 48000)
    audio_channel_count = int(audio_stream_info.get("channels") or 2)
    audio_bits_per_sample = normalize_audio_depth(int(audio_stream_info.get("bits_per_sample") or 16))
    print(f"Using audio stream {audio_stream} for {video_path.name}", flush=True)

    with tempfile.TemporaryDirectory() as tmpdir:
        wav_path = Path(tmpdir) / f"{video_path.stem}.wav"
        extract_audio_for_transcription(video_path, audio_stream, wav_path)
        transcript_segments, word_spans = transcribe_audio(wav_path, model_name=model_name, language="zh")
        english_segments: list[Segment] = []
        english_words: list[WordSpan] = []
        if english_doc_units:
            english_segments, english_words = transcribe_audio(wav_path, model_name=model_name, language="en")

    print(f"Transcribed {len(transcript_segments)} segments and {len(word_spans)} words", flush=True)
    silences = detect_silences(video_path, audio_stream)
    silence_cuts = build_cut_ranges_from_silence(silences, total_duration)
    segment_matches = {seg.index: best_doc_match(seg.text, doc_sentences) for seg in transcript_segments}
    false_start_segments = detect_false_start_segments(transcript_segments, segment_matches)
    conservative_protected_segments, conservative_alignment_stats = align_segments_to_doc(
        transcript_segments,
        doc_sentences,
        min_score=DOC_ALIGN_MIN_SCORE,
        max_skip=DOC_ALIGN_MAX_SKIP,
        max_group=DOC_ALIGN_MAX_GROUP,
        global_search=True,
    )
    grouped_protected_segments, grouped_alignment_stats = select_doc_aligned_segments(
        transcript_segments,
        segment_matches,
        false_start_segments,
    )
    protected_segments = conservative_protected_segments | grouped_protected_segments
    alignment_stats = {
        "matched_doc_units": max(
            conservative_alignment_stats["matched_doc_units"],
            grouped_alignment_stats["matched_doc_units"],
        )
    }
    protected_segments, protected_cleanup_stats = prune_protected_segments(
        transcript_segments,
        segment_matches,
        protected_segments,
    )
    removed_segments, removal_stats = identify_segments_to_remove(transcript_segments, doc_sentences, protected_segments)
    removed_segments |= false_start_segments
    removal_stats["repeat_segments"] += len(false_start_segments) + protected_cleanup_stats["repeat_segments"]
    false_start_segments_removed = len(false_start_segments) + protected_cleanup_stats["false_start_segments"]
    kept_segment_indexes = protected_segments - removed_segments
    keep_segments = build_keep_segments_from_words(word_spans, kept_segment_indexes, total_duration)
    keep_segments = split_keep_segments_on_silence(keep_segments, silence_cuts, total_duration)
    english_keep_segments, english_alignment_stats = find_english_keep_segments(
        english_segments,
        english_words,
        english_doc_units,
        total_duration,
    )
    keep_segments.extend(english_keep_segments)
    keep_segments = merge_keep_segments(keep_segments, total_duration)
    keep_segments = apply_keep_refinements(video_path.stem, keep_segments, total_duration)

    output_id = video_path.stem
    version_keys = [output_id, *legacy_output_ids]
    version = resolve_output_version(target_dir, version_keys, forced_version)

    source_media_metadata = ffprobe_media_metadata(video_path) if "aaf" in timeline_formats else None

    suffix = f"_v{version}"
    output_stem = f"{output_id}_edited{suffix}"
    output_video = target_dir / f"{output_stem}.mp4"
    render_video(video_path, output_video, keep_segments, audio_stream, rotate_value, playback_speed)
    output_probe = ffprobe_json(output_video)
    output_stream = next(stream for stream in output_probe["streams"] if stream["codec_type"] == "video")
    output_duration = float(output_probe["format"]["duration"])
    output_timelines: dict[str, str] = {}
    for timeline_format in timeline_formats:
        output_timeline = target_dir / f"{output_stem}.{timeline_format}"
        if timeline_format == "edl":
            write_edl(
                output_timeline,
                video_path,
                output_stem,
                keep_segments,
                total_duration,
                frame_rate,
                playback_speed,
                source_start_timecode,
            )
        elif timeline_format == "xml":
            write_xmeml(
                output_timeline,
                video_path,
                output_stem,
                total_duration,
                keep_segments,
                frame_rate,
                int(output_stream["width"]),
                int(output_stream["height"]),
                audio_sample_rate,
                audio_channel_count,
                audio_bits_per_sample,
            )
        elif timeline_format == "otio":
            write_otio(
                output_timeline,
                video_path,
                output_stem,
                total_duration,
                keep_segments,
                frame_rate,
                playback_speed,
            )
        elif timeline_format == "aaf":
            if source_media_metadata is None:
                raise ValueError("AAF export requires source media metadata")
            write_aaf(
                output_timeline,
                video_path,
                output_stem,
                keep_segments,
                source_media_metadata,
            )
        else:
            raise ValueError(f"Unsupported timeline format: {timeline_format}")
        output_timelines[timeline_format] = str(output_timeline)
    remove_unrequested_timeline_outputs(target_dir, output_stem, timeline_formats)

    retained_source_duration = sum(seg.duration for seg in keep_segments)
    return {
        "video": video_path.name,
        "doc": doc_path.name,
        "output_version": version,
        "audio_stream": audio_stream,
        "output_speed": playback_speed,
        "silence_detected": len(silences),
        "long_pause_cuts": len(silence_cuts),
        "matched_doc_units": alignment_stats["matched_doc_units"],
        "matched_english_doc_units": english_alignment_stats["matched_doc_units"],
        "repeat_segments_removed": removal_stats["repeat_segments"],
        "filler_segments_removed": removal_stats["filler_segments"],
        "false_start_segments_removed": false_start_segments_removed,
        "transcript_segments": len(transcript_segments),
        "word_spans": len(word_spans),
        "keep_segments": len(keep_segments),
        "english_doc_units": len(english_doc_units),
        "original_duration": round(total_duration, 2),
        "retained_source_duration": round(retained_source_duration, 2),
        "final_duration": round(output_duration, 2),
        "removed_source_duration": round(total_duration - retained_source_duration, 2),
        "timeline_formats": timeline_formats,
        "aaf_speed_matches_review": abs(playback_speed - 1.0) < 1e-6 if "aaf" in timeline_formats else None,
        "output_video": str(output_video),
        "output_timelines": output_timelines,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=".")
    parser.add_argument("--source-doc-dir", default="SourceDoc")
    parser.add_argument("--source-video-dir", default="SourceVideo")
    parser.add_argument("--target-dir", default="TargetVideo")
    parser.add_argument("--model", default="small")
    parser.add_argument("--version", type=int, default=None)
    parser.add_argument("--speed", type=float, default=OUTPUT_SPEED)
    parser.add_argument("--timeline-format", choices=SUPPORTED_TIMELINE_FORMATS, default=None)
    parser.add_argument("--timeline-formats", default=None)
    args = parser.parse_args()
    requested_timeline_formats = normalize_timeline_formats(
        args.timeline_formats or args.timeline_format or "xml"
    )

    root = Path(args.root).resolve()
    source_doc = root / args.source_doc_dir
    source_video = root / args.source_video_dir
    target_dir = root / args.target_dir
    target_dir.mkdir(parents=True, exist_ok=True)

    doc_map: dict[str, tuple[str, Path]] = {}
    for doc_path in sorted(source_doc.glob("*"), key=lambda path: (0 if path.suffix.lower() == ".docx" else 1, path.name.lower())):
        if doc_path.suffix.lower() not in DOC_EXTENSIONS:
            continue
        extracted = extract_leading_numeric_id(doc_path.stem)
        if extracted:
            normalized_id, canonical_id = extracted
            doc_map.setdefault(normalized_id, (canonical_id, doc_path))

    summaries = []
    for video_path in sorted(source_video.glob("*")):
        if video_path.suffix.lower() not in {".mov", ".mp4", ".mxf"}:
            continue
        normalized_id = extract_numeric_id_anywhere(video_path.stem)
        if not normalized_id or normalized_id not in doc_map:
            print(f"Skipping {video_path.name}: no matching source document found", file=sys.stderr)
            continue
        canonical_id, doc_path = doc_map[normalized_id]
        summaries.append(
            process_one(
                video_path,
                doc_path,
                target_dir,
                args.model,
                args.version,
                args.speed,
                [canonical_id] if canonical_id != video_path.stem else [],
                requested_timeline_formats,
            )
        )

    summary_path = target_dir / "edit_summary.json"
    summary_path.write_text(json.dumps(summaries, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved summary to {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
