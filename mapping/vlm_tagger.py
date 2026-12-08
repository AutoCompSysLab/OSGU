"""
mapping/vlm_tagger.py
=====================
VLM-based per-frame tagger that produces the open-vocabulary text prompt for
the LLMDet detector. The idea of tagging each keyframe with a VLM before
detection follows KeySG; the prompts and code below are our own.

Uses the OpenAI Responses API with a JSON schema (only the openai SDK is needed).
"""

from __future__ import annotations

import base64
import io
import json
import logging
from typing import List, Optional

from PIL import Image

logger = logging.getLogger(__name__)


# System prompts for per-image object tagging.
_TAG_ROLE = (
    "You label the objects that appear in one RGB photo of an indoor scene. "
    "Go through the whole image and name each kind of object you can actually see. "
    "Never guess: an object that is not clearly visible must be left out.\n\n"
)
_TAG_RULE_NOUNS = (
    "- Give plain object names only. Leave out colors, materials, sizes, quantities, and positions.\n"
)
_TAG_RULE_SYNONYMS = (
    "- List each category once. When several words mean the same thing, keep the everyday one "
    "(for example: chair, table, sofa, door, window, {bg_examples}cabinet, shelf, monitor, keyboard, "
    "mouse, lamp, bin, picture, plant).\n"
)
_TAG_RULE_PARTS = (
    # [HANDLE-EXCLUDE] removing this rule makes the tagger return handle-like parts again.
    "- Components of a larger object are not separate tags. Skip handles, knobs, pulls, latches, and "
    "hinges, and name the object they belong to instead (write 'door' or 'drawer', not 'door handle' "
    "or 'drawer pull').\n"
)
_TAG_RULE_FORMAT = (
    "- Write every name in lowercase and in singular form.\n"
    "- Reply with a JSON array of strings and nothing else."
)

SYSTEM_INSTRUCTION_TAGGING = (
    _TAG_ROLE
    + "Guidelines:\n"
    + _TAG_RULE_NOUNS
    + _TAG_RULE_SYNONYMS.format(bg_examples="wall, floor, ")
    + "- Structural elements and furniture count as objects: add door, window, wall, floor, and "
      "ceiling whenever they are visible.\n"
    + _TAG_RULE_PARTS
    + _TAG_RULE_FORMAT
)

# Variant that leaves out architectural background (wall, floor, ceiling).
# Doors and windows are still tagged.
SYSTEM_INSTRUCTION_TAGGING_NO_BG = (
    _TAG_ROLE
    + "Guidelines:\n"
    + _TAG_RULE_NOUNS
    + _TAG_RULE_SYNONYMS.format(bg_examples="")
    + "- Add door and window whenever they are visible, but leave out wall, floor, and ceiling.\n"
    + _TAG_RULE_PARTS
    + _TAG_RULE_FORMAT
)

# Response schema enforced through the API (no Pydantic dependency).
_OBJECT_TAG_SCHEMA = {
    "type": "object",
    "properties": {
        "tags": {
            "type": "array",
            "items": {"type": "string"},
        }
    },
    "required": ["tags"],
    "additionalProperties": False,
}


class VLMTagger:
    """
    Per-image VLM tagger (OpenAI gpt-5-mini etc.).

    한 PIL 이미지 → ``["chair", "table", ...]`` (lowercase, deduped, capped).
    LLMDet 의 ``text_prompt`` 후보 단어 풀로 그대로 사용 가능.
    """

    def __init__(
        self,
        provider: str = "openai",
        model: str = "gpt-5-mini",
        max_tags: int = 50,
        detail: str = "high",
        reasoning_effort: str = "low",
        exclude_background: bool = False,
        background_labels: tuple = ("wall", "floor", "ceiling"),
    ) -> None:
        prov = (provider or "openai").lower().strip()
        if prov not in ("openai", "gpt", "openai_api"):
            raise ValueError(
                f"VLMTagger currently supports provider='openai' only (got '{provider}'). "
                "Add a new backend here if you need Ollama/etc."
            )
        self.provider = "openai"
        self.model = model
        self.max_tags = int(max_tags)
        self.detail = detail
        self.reasoning_effort = reasoning_effort
        # When True, the no-background system prompt is used and any background
        # tag that slips through (incl. simple plural variants) is dropped.
        self.exclude_background = bool(exclude_background)
        bg = {str(s).strip().lower() for s in (background_labels or ()) if str(s).strip()}
        self._background_tags = bg | {f"{b}s" for b in bg}  # singular + naive plural
        self._client = None  # lazy

    # ── internal ─────────────────────────────────────────────────────────
    def _ensure_client(self):
        if self._client is None:
            try:
                from openai import OpenAI  # type: ignore
            except Exception as e:
                raise ImportError(
                    "VLMTagger requires the 'openai' python package. "
                    "Install with `pip install openai`."
                ) from e
            self._client = OpenAI()
        return self._client

    @staticmethod
    def _encode_image_data_url(image: Image.Image, fmt: str = "JPEG") -> str:
        if image.mode != "RGB":
            image = image.convert("RGB")
        buf = io.BytesIO()
        image.save(buf, format=fmt)
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        mime = "image/jpeg" if fmt.upper() == "JPEG" else f"image/{fmt.lower()}"
        return f"data:{mime};base64,{b64}"

    # ── public ───────────────────────────────────────────────────────────
    def tag_image(self, image: Image.Image, max_tags: Optional[int] = None) -> List[str]:
        """
        한 RGB PIL 이미지에서 visible object categories 추출.

        Returns
        -------
        List[str]
            소문자 단수 명사 단어, dedup, ``max_tags`` 상한. 실패 시 빈 리스트.
        """
        client = self._ensure_client()
        cap = int(max_tags if max_tags is not None else self.max_tags)
        data_url = self._encode_image_data_url(image)
        user_prompt = (
            f"Name the object categories visible in this photo. "
            f"Return no more than {cap} names."
        )

        instructions = (
            SYSTEM_INSTRUCTION_TAGGING_NO_BG
            if self.exclude_background
            else SYSTEM_INSTRUCTION_TAGGING
        )
        try:
            response = client.responses.create(
                model=self.model,
                instructions=instructions,
                input=[
                    {
                        "role": "user",
                        "content": [
                            {"type": "input_text", "text": user_prompt},
                            {
                                "type": "input_image",
                                "image_url": data_url,
                                "detail": self.detail,
                            },
                        ],
                    }
                ],
                text={
                    "format": {
                        "type": "json_schema",
                        "name": "ObjectTag",
                        "schema": _OBJECT_TAG_SCHEMA,
                        "strict": True,
                    }
                },
                reasoning={"effort": self.reasoning_effort},
            )
            text = getattr(response, "output_text", None) or "{}"
            data = json.loads(text)
            raw_tags = data.get("tags", []) if isinstance(data, dict) else []
        except Exception as e:
            logger.warning(f"VLMTagger.tag_image failed: {e}")
            return []

        # normalize: lowercase, strip, drop empty, dedup preserve order
        seen, out = set(), []
        for t in raw_tags:
            if not isinstance(t, str):
                continue
            k = t.strip().lower()
            if not k or k in seen:
                continue
            # 2nd safety net: drop background tags the VLM kept despite the prompt.
            if self.exclude_background and k in self._background_tags:
                continue
            seen.add(k)
            out.append(k)
        return out[:cap]
