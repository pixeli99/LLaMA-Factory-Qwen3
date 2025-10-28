#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import json
import os
import random
import re
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple

import datasets
from datasets import Features, Sequence, Split, SplitGenerator, Value, load_dataset
from PIL import Image, ImageChops, ImageColor, ImageDraw, ImageFont


@dataclass
class RenderConfig:
    width: int = 1024
    padding: int = 24
    fontsize: int = 40
    line_height: float = 1.35
    bg: str = "#FFFFFF"
    fg: str = "#111111"
    align: str = "left"
    trim_margin: int = 8
    font_path: Optional[str] = None


@dataclass
class InterleaveConfig:
    segment_pattern: re.Pattern
    min_frames: int
    max_frames: int
    frame_min_chars: int
    frame_max_chars: int
    frame_span: int
    truncate_long_segments: bool
    allow_existing_token: bool
    image_token: str


def _pick_linux_font(font_path: Optional[str], size: int) -> ImageFont.FreeTypeFont:
    candidates: List[str] = []
    if font_path:
        candidates.append(font_path)
    candidates.extend(
        [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
            "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
        ]
    )
    for candidate in candidates:
        if candidate and os.path.exists(candidate):
            try:
                return ImageFont.truetype(candidate, size=size)
            except Exception:
                continue
    return ImageFont.load_default()


def _safe_text_bbox(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.FreeTypeFont) -> Tuple[int, int, int, int]:
    text = text or ""
    try:
        return draw.textbbox((0, 0), text, font=font)
    except Exception:
        pass
    try:
        bbox = font.getbbox(text)
        if isinstance(bbox, tuple):
            if len(bbox) >= 4:
                return (bbox[0], bbox[1], bbox[2], bbox[3])
            if len(bbox) == 2:
                return (0, 0, bbox[0], bbox[1])
    except Exception:
        pass
    try:
        width, height = font.getsize(text)
    except Exception:
        width = height = 0
    return (0, 0, width, height)


def _measure_text_width(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.FreeTypeFont) -> int:
    text = text or ""
    if not text:
        return 0
    try:
        return int(draw.textlength(text, font=font))
    except Exception:
        bbox = _safe_text_bbox(draw, text, font)
        return max(0, int(bbox[2] - bbox[0]))


def _tokenize_mixed_line(para: str) -> List[str]:
    tokens: List[str] = []
    buffer = ""
    for ch in para:
        if ("a" <= ch <= "z") or ("A" <= ch <= "Z") or ("0" <= ch <= "9") or ch == "_":
            buffer += ch
        else:
            if buffer:
                tokens.append(buffer)
                buffer = ""
            tokens.append(ch)
    if buffer:
        tokens.append(buffer)
    return tokens


def _wrap_paragraph_to_width(para: str, draw: ImageDraw.ImageDraw, font: ImageFont.FreeTypeFont, max_width: int) -> List[str]:
    lines: List[str] = []
    line = ""
    tokens = _tokenize_mixed_line(para)
    for token in tokens:
        probe = line + token
        width = _measure_text_width(draw, probe, font)
        if width <= max_width:
            line = probe
        else:
            if len(token) > 1 and _measure_text_width(draw, token, font) > max_width:
                for ch in token:
                    probe_ch = line + ch
                    if _measure_text_width(draw, probe_ch, font) <= max_width:
                        line = probe_ch
                    else:
                        if line:
                            lines.append(line)
                        line = ch
            else:
                if line:
                    lines.append(line)
                line = token
    if line:
        lines.append(line)
    return lines


def _layout_text_to_lines(
    text: str,
    font: ImageFont.FreeTypeFont,
    width: int,
    padding: int,
    line_height_multiplier: float,
    draw: ImageDraw.ImageDraw,
) -> Tuple[List[str], int]:
    paragraphs = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    max_width = max(1, width - 2 * padding)
    lines: List[str] = []
    for para in paragraphs:
        if para.strip() == "":
            lines.append("")
        else:
            lines.extend(_wrap_paragraph_to_width(para, draw, font, max_width))

    sample = "Ag国pqjy"
    x0, y0, x1, y1 = _safe_text_bbox(draw, sample, font)
    base_line_height = max(1, (y1 - y0))
    line_height = int(base_line_height * line_height_multiplier)
    if line_height <= 0:
        line_height = base_line_height
    return lines, max(1, line_height)


def _render_page(
    lines: List[str],
    width: int,
    padding: int,
    line_height: int,
    font: ImageFont.FreeTypeFont,
    bg_rgb: Tuple[int, int, int],
    fg_rgb: Tuple[int, int, int],
    align: str,
) -> Image.Image:
    total_height = 2 * padding + max(1, len(lines)) * line_height
    image = Image.new("RGB", (width, total_height), bg_rgb)
    draw = ImageDraw.Draw(image)
    x_left = padding
    y = padding
    column_width = width - 2 * padding
    for line in lines:
        line_width = _measure_text_width(draw, line, font)
        if align == "left":
            x = x_left
        elif align == "center":
            x = x_left + (column_width - line_width) // 2
        else:
            x = x_left + (column_width - line_width)
        draw.text((x, y), line, font=font, fill=fg_rgb)
        y += line_height
    return image


def _trim_to_content(image: Image.Image, bg_rgb: Tuple[int, int, int], keep_margin: int) -> Image.Image:
    background = Image.new(image.mode, image.size, bg_rgb)
    diff = ImageChops.difference(image, background)
    bbox = diff.getbbox()
    if not bbox:
        return image
    x0 = max(0, bbox[0] - keep_margin)
    y0 = max(0, bbox[1] - keep_margin)
    x1 = min(image.size[0], bbox[2] + keep_margin)
    y1 = min(image.size[1], bbox[3] + keep_margin)
    return image.crop((x0, y0, x1, y1))


def render_text_frame(text: str, cfg: RenderConfig) -> Image.Image:
    font = _pick_linux_font(cfg.font_path, cfg.fontsize)
    bg_rgb = ImageColor.getrgb(cfg.bg)
    fg_rgb = ImageColor.getrgb(cfg.fg)

    tmp = Image.new("RGB", (max(10, cfg.width), 10), bg_rgb)
    draw = ImageDraw.Draw(tmp)
    lines, line_height = _layout_text_to_lines(text, font, cfg.width, cfg.padding, cfg.line_height, draw)

    page = _render_page(lines, cfg.width, cfg.padding, line_height, font, bg_rgb, fg_rgb, cfg.align)
    if cfg.trim_margin >= 0:
        page = _trim_to_content(page, bg_rgb, cfg.trim_margin)
    return page


def _max_non_overlapping(blocks: List[Tuple[int, int, str]]) -> int:
    last_end = -1
    count = 0
    for start, end, _ in sorted(blocks, key=lambda item: item[1]):
        if start >= last_end:
            count += 1
            last_end = end
    return count


def _build_candidates(
    parts: List[str],
    cfg: InterleaveConfig,
    normalize: Callable[[str], str],
) -> List[Tuple[int, int, str]]:
    max_span = max(1, cfg.frame_span)
    candidates: List[Tuple[int, int, str]] = []

    for idx in range(0, len(parts), 2):
        current = idx
        collected: List[str] = []
        previous_combined: Optional[str] = None
        for _ in range(1, max_span + 1):
            if current >= len(parts):
                break
            collected.append(parts[current])
            if current + 1 < len(parts):
                collected.append(parts[current + 1])
            current += 2

            combined = normalize("".join(collected))
            if not combined:
                continue
            if previous_combined is not None and combined == previous_combined:
                continue
            previous_combined = combined

            length = len(combined)
            text_for_frame = combined
            if length < cfg.frame_min_chars:
                continue
            if cfg.frame_max_chars > 0 and length > cfg.frame_max_chars:
                if cfg.truncate_long_segments:
                    text_for_frame = text_for_frame[: cfg.frame_max_chars].rstrip()
                    if len(text_for_frame) < cfg.frame_min_chars:
                        continue
                else:
                    continue

            candidates.append((idx, current, text_for_frame))

    return candidates


def build_interleaved_content(
    text: str,
    rng: random.Random,
    cfg: InterleaveConfig,
    normalizer: Optional[Callable[[str], str]] = None,
) -> Optional[Tuple[str, List[str]]]:
    if not text:
        return None
    if not cfg.allow_existing_token and cfg.image_token in text:
        return None

    normalizer = normalizer or (lambda value: value.strip())

    parts = cfg.segment_pattern.split(text)
    if not parts:
        return None

    candidates = _build_candidates(parts, cfg, normalizer)
    if not candidates:
        return None

    max_possible = _max_non_overlapping(candidates)
    if max_possible == 0:
        return None

    max_frames = min(cfg.max_frames, max_possible)
    if max_frames <= 0:
        return None
    min_frames = max(1, min(cfg.min_frames, max_frames))
    target_frames = rng.randint(min_frames, max_frames)

    selected: List[Tuple[int, int, str]] = []
    for _ in range(10):
        shuffled = candidates[:]
        rng.shuffle(shuffled)
        trial: List[Tuple[int, int, str]] = []
        last_end = -1
        for start, end, payload in shuffled:
            if start >= last_end:
                trial.append((start, end, payload))
                last_end = end
                if len(trial) == target_frames:
                    break
        if len(trial) >= min_frames:
            selected = trial[:target_frames]
            break

    if not selected:
        trial = []
        last_end = -1
        for start, end, payload in sorted(candidates, key=lambda item: item[1]):
            if start >= last_end:
                trial.append((start, end, payload))
                last_end = end
                if len(trial) == target_frames:
                    break
        if len(trial) >= min_frames:
            selected = trial[:target_frames]

    if not selected:
        return None

    selected.sort(key=lambda item: item[0])

    frame_texts: List[str] = []
    assembled: List[str] = []
    block_iter = iter(selected)
    current_block = next(block_iter, None)
    idx = 0
    while idx < len(parts):
        if current_block and idx == current_block[0]:
            frame_texts.append(current_block[2])
            assembled.append(cfg.image_token)
            idx = current_block[1]
            current_block = next(block_iter, None)
        else:
            assembled.append(parts[idx])
            idx += 1

    if not frame_texts:
        return None

    user_content = "".join(assembled)
    return user_content, frame_texts


@dataclass
class OnlineInterleaveSettings:
    dataset_id: str
    subset: Optional[str]
    split_mapping: Dict[str, str]
    text_field: str
    response_field: Optional[str]
    assistant_mode: str
    image_token: str
    max_samples: Optional[int]
    segment_pattern: str
    min_frames: int
    max_frames: int
    frame_span: int
    frame_min_chars: int
    frame_max_chars: int
    truncate_long_segments: bool
    allow_existing_token: bool
    seed: int
    streaming: bool
    render_cfg: RenderConfig


def _load_settings(base_dir: Path, cfg_file: str) -> OnlineInterleaveSettings:
    env_override = os.environ.get("INTERLEAVE_ONLINE_CONFIG")
    cfg_path = Path(env_override) if env_override else (base_dir / cfg_file)
    if not cfg_path.exists():
        raise FileNotFoundError(f"Interleave config not found at {cfg_path}.")

    with cfg_path.open("r", encoding="utf-8") as fh:
        payload = json.load(fh)

    split_mapping = payload.get("split_mapping") or {}
    if not split_mapping:
        base_split = payload.get("split", "train")
        split_mapping = {"train": base_split}

    max_samples = payload.get("max_samples")
    if isinstance(max_samples, int) and max_samples <= 0:
        max_samples = None
    elif max_samples is not None and not isinstance(max_samples, int):
        raise ValueError("`max_samples` must be an integer if provided.")

    render_payload = payload.get("render", {})
    render_cfg = RenderConfig(
        width=int(render_payload.get("width", 1024)),
        padding=int(render_payload.get("padding", 24)),
        fontsize=int(render_payload.get("fontsize", 40)),
        line_height=float(render_payload.get("line_height", 1.35)),
        bg=str(render_payload.get("bg", "#FFFFFF")),
        fg=str(render_payload.get("fg", "#111111")),
        align=str(render_payload.get("align", "left")),
        trim_margin=int(render_payload.get("trim_margin", 8)),
        font_path=render_payload.get("font"),
    )

    return OnlineInterleaveSettings(
        dataset_id=str(payload["dataset_id"]),
        subset=payload.get("subset"),
        split_mapping={str(k): str(v) for k, v in split_mapping.items()},
        text_field=str(payload.get("text_field", "text")),
        response_field=payload.get("response_field"),
        assistant_mode=str(payload.get("assistant_mode", "dataset")),
        image_token=str(payload.get("image_token", "<image>")),
        max_samples=max_samples,
        segment_pattern=str(payload.get("segment_pattern", r"([,，。．\.!?！？])")),
        min_frames=int(payload.get("min_frames", 1)),
        max_frames=int(payload.get("max_frames", 3)),
        frame_span=int(payload.get("frame_span", 1)),
        frame_min_chars=int(payload.get("frame_min_chars", 32)),
        frame_max_chars=int(payload.get("frame_max_chars", 400)),
        truncate_long_segments=bool(payload.get("truncate_long_segments", False)),
        allow_existing_token=bool(payload.get("allow_existing_token", False)),
        seed=int(payload.get("seed", 42)),
        streaming=bool(payload.get("streaming", True)),
        render_cfg=render_cfg,
    )


def _resolve_assistant_content(
    example: Dict[str, Any],
    original_text: str,
    settings: OnlineInterleaveSettings,
) -> Optional[str]:
    mode = settings.assistant_mode.lower()
    if mode == "dataset":
        if settings.response_field and isinstance(example.get(settings.response_field), str):
            return example[settings.response_field]
        return None
    if mode == "duplicate_user":
        return original_text
    if mode == "empty":
        return ""
    if mode == "none":
        return None
    raise ValueError(f"Unsupported assistant_mode: {settings.assistant_mode}")


class InterleaveOnlineConfig(datasets.BuilderConfig):
    def __init__(self, *, config_file: str = "config.json", description: str = "", **kwargs: Any) -> None:
        super().__init__(version=datasets.Version("1.0.0"), description=description, **kwargs)
        self.config_file = config_file


class InterleaveOnline(datasets.GeneratorBasedBuilder):
    BUILDER_CONFIG_CLASS = InterleaveOnlineConfig
    BUILDER_CONFIGS = [
        InterleaveOnlineConfig(name="default"),
    ]
    DEFAULT_CONFIG_NAME = "default"

    def _info(self) -> datasets.DatasetInfo:
        features = Features(
            {
                "messages": Sequence({"role": Value("string"), "content": Value("string")}),
                "images": Sequence({"bytes": Value("binary"), "path": Value("string")}),
            }
        )
        return datasets.DatasetInfo(
            description="Online interleave dataset that renders selected text segments as images.",
            features=features,
        )

    def _split_generators(self, dl_manager: datasets.DownloadManager) -> List[SplitGenerator]:
        data_dir = Path(self.config.data_dir or Path(__file__).parent)
        settings = _load_settings(data_dir, self.config.config_file)
        self._settings = settings  # cache for later use
        generators = []
        for split_name, base_split in settings.split_mapping.items():
            split_enum = getattr(Split, split_name.upper(), split_name)
            generators.append(SplitGenerator(name=split_enum, gen_kwargs={"split": base_split}))
        return generators

    def _generate_examples(self, split: str) -> Iterator[Tuple[int, Dict[str, Any]]]:
        settings: OnlineInterleaveSettings = getattr(self, "_settings", None)
        if settings is None:
            data_dir = Path(self.config.data_dir or Path(__file__).parent)
            settings = _load_settings(data_dir, self.config.config_file)

        rng = random.Random(settings.seed)
        try:
            segment_pattern = re.compile(settings.segment_pattern)
        except re.error as exc:
            raise ValueError(f"Invalid segment pattern '{settings.segment_pattern}': {exc}") from exc

        interleave_cfg = InterleaveConfig(
            segment_pattern=segment_pattern,
            min_frames=settings.min_frames,
            max_frames=settings.max_frames,
            frame_min_chars=settings.frame_min_chars,
            frame_max_chars=settings.frame_max_chars,
            frame_span=settings.frame_span,
            truncate_long_segments=settings.truncate_long_segments,
            allow_existing_token=settings.allow_existing_token,
            image_token=settings.image_token,
        )

        hf_dataset = load_dataset(
            settings.dataset_id,
            settings.subset,
            split=split,
            streaming=settings.streaming,
        )

        max_samples = settings.max_samples
        produced = 0
        for example in hf_dataset:
            if max_samples is not None and produced >= max_samples:
                break
            if not isinstance(example, dict):
                continue

            raw_text = example.get(settings.text_field)
            if not isinstance(raw_text, str):
                continue
            stripped_text = raw_text.strip()
            if not stripped_text:
                continue

            result = build_interleaved_content(stripped_text, rng, interleave_cfg)
            if result is None:
                continue
            user_content, frame_texts = result
            if not frame_texts:
                continue

            assistant_content = _resolve_assistant_content(example, stripped_text, settings)
            if assistant_content is None:
                continue

            image_entries: List[Dict[str, Any]] = []
            for frame_text in frame_texts:
                rendered = render_text_frame(frame_text, settings.render_cfg)
                buffer = BytesIO()
                try:
                    rendered.save(buffer, format="PNG")
                    image_entries.append({"bytes": buffer.getvalue(), "path": ""})
                finally:
                    buffer.close()
                    rendered.close()

            messages: List[Dict[str, str]] = [{"role": "user", "content": user_content}]
            messages.append({"role": "assistant", "content": assistant_content})
            yield produced, {"messages": messages, "images": image_entries}
            produced += 1
