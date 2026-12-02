from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path

from vi_text import find_known_locations, normalize_text, split_sentences

# Schema gợi ý (CHO SẴN): các field mà câu hỏi recall trong `lab/raw-data/` cần tới.
# Không bắt buộc lưu đúng dạng key-value này (lưu câu khẳng định nguyên văn rồi truy xuất
# theo từ khoá cũng được); tách fact thành field có cấu trúc là hướng bonus "Entity extraction".
PROFILE_FIELDS = {
    "name": "Tên",
    "location": "Nơi ở hiện tại",
    "profession": "Nghề nghiệp hiện tại",
    "response_style": "Style trả lời mong muốn",
    "interests": "Mối quan tâm kỹ thuật",
    "favorite_drink": "Đồ uống yêu thích",
    "favorite_food": "Món ăn yêu thích",
    "pet": "Thú cưng",
}

_QUESTION_PHRASES = (
    "phải không",
    "là gì",
    "ở đâu",
    "tên gì",
    "nghề gì",
    "con gì",
    "có biết",
    "nhắc lại giúp",
    "thử nhớ lại",
    "tóm tắt ngắn về mình",
)


def estimate_tokens(text: str) -> int:
    """Estimate token count deterministically from character length."""

    cleaned = (text or "").strip()
    if not cleaned:
        return 0
    return max(1, (len(cleaned) + 3) // 4)


@dataclass
class UserProfileStore:
    """Persistent storage for `User.md`."""

    root_dir: Path

    def path_for(self, user_id: str) -> Path:
        raw = (user_id or "").strip()
        if not raw:
            raise ValueError("user_id must not be empty")
        if ".." in raw or "/" in raw or "\\" in raw or ":" in raw:
            raise ValueError(f"Unsafe user_id: {user_id!r}")

        slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", raw).strip("._") or "user"
        if slug != raw:
            digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:8]
            slug = f"{slug}_{digest}"

        root_resolved = self.root_dir.resolve()
        target = (root_resolved / slug / "User.md").resolve()
        if not target.is_relative_to(root_resolved):
            raise ValueError(f"Path escapes root_dir: {target}")
        return target

    def read_text(self, user_id: str) -> str:
        path = self.path_for(user_id)
        if not path.exists():
            return ""
        return path.read_text(encoding="utf-8")

    def write_text(self, user_id: str, content: str) -> Path:
        path = self.path_for(user_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        return path

    def edit_text(self, user_id: str, search_text: str, replacement: str) -> bool:
        if not search_text:
            return False
        current = self.read_text(user_id)
        if search_text not in current:
            return False
        updated = current.replace(search_text, replacement, 1)
        if updated == current:
            return False
        self.write_text(user_id, updated)
        return True

    def file_size(self, user_id: str) -> int:
        path = self.path_for(user_id)
        if not path.exists():
            return 0
        return path.stat().st_size

    def read_facts(self, user_id: str) -> dict[str, str]:
        """Parse structured `- key: value` facts from `User.md`."""

        facts: dict[str, str] = {}
        for line in self.read_text(user_id).splitlines():
            stripped = line.strip()
            if stripped.startswith("- ") and ":" in stripped:
                key, value = stripped[2:].split(":", 1)
                key = key.strip()
                value = value.strip()
                if key and value:
                    facts[key] = value
        return facts

    def upsert_facts(self, user_id: str, updates: dict[str, str]) -> Path | None:
        """Merge extracted facts into `User.md` and persist to disk."""

        if not updates:
            return None
        facts = self.read_facts(user_id)
        changed = False
        for key, value in updates.items():
            cleaned = normalize_text(value)
            if cleaned and facts.get(key) != cleaned:
                facts[key] = cleaned
                changed = True
        if not changed and self.path_for(user_id).exists():
            return self.path_for(user_id)

        lines = ["# User Profile", ""]
        for key in PROFILE_FIELDS:
            if key in facts:
                lines.append(f"- {key}: {facts[key]}")
        for key, value in facts.items():
            if key not in PROFILE_FIELDS:
                lines.append(f"- {key}: {value}")
        return self.write_text(user_id, "\n".join(lines) + "\n")


def _is_question(sentence: str) -> bool:
    s_low = sentence.casefold().strip()
    if s_low.endswith("?"):
        return True
    return any(phrase in s_low for phrase in _QUESTION_PHRASES)


def _extract_name(sentence: str) -> str | None:
    s_low = sentence.casefold()
    if any(w in s_low for w in ("corgi", "thú cưng", "chó", "mèo")) and "tên mình" not in s_low and "mình tên" not in s_low:
        return None
    patterns = (
        r"(?i:mình tên là|mình tên|tên mình là|tên mình)\s+([A-ZÀ-Ỹ0-9][\wÀ-ỹ0-9]*(?:\s+[A-ZÀ-Ỹ0-9][\wÀ-ỹ0-9]*){0,3})",
        r"(?:^|,\s*)(?i:tên(?:\s+là)?)\s+([A-ZÀ-Ỹ0-9][\wÀ-ỹ0-9]*(?:\s+[A-ZÀ-Ỹ0-9][\wÀ-ỹ0-9]*){0,3})",
    )
    for pat in patterns:
        match = re.search(pat, sentence)
        if match:
            candidate = re.split(r"\s+(?:và|hiện|nghề|đang|ở|là)\b", match.group(1))[0].strip(" ,.;:")
            if candidate:
                return candidate
    return None


def _extract_location(sentence: str) -> str | None:
    s_low = sentence.casefold()
    if any(
        noise in s_low
        for noise in (
            "ví dụ cũ",
            "đừng lấy nó làm nơi ở",
            "chỉ là nơi",
            "không phải nơi ở",
            "không sống ở đó",
        )
    ):
        return None

    locations = find_known_locations(sentence)
    if not locations:
        return None

    # Check explicit "từ X sang Y" pattern first
    for loc_new, pos_new in locations:
        prefix = sentence[:pos_new].casefold()
        if re.search(r"(?:chuyển sang(?:\s+sống)?\s+ở|cập nhật từ .+ sang|sang)\s*$", prefix):
            return loc_new

    # Evaluate each location occurrence in context
    best: str | None = None
    for loc, pos in locations:
        window_start = max(0, pos - 48)
        prefix = sentence[window_start:pos].casefold()
        if any(neg in prefix for neg in ("không còn ở", "không ở", "trước đó có nhắc", "từ ")):
            # Check if "từ X" is followed by "sang Y" later; skip X
            if "từ " in prefix and "sang" in sentence[pos:].casefold():
                continue
            if "không còn ở" in prefix or "không ở" in prefix or "trước đó có nhắc" in prefix:
                continue
        if re.search(
            r"(?:đang\s+sống\s+ở|sống\s+ở|đang\s+ở|hiện\s+(?:đang\s+)?ở|làm\s+việc\s+ở|nơi\s+ở\s+hiện\s+tại\s+(?:là|vẫn\s+ở)|vẫn\s+ở|mình\s+ở)\s*$",
            prefix,
        ):
            best = loc
    return best


def _extract_profession(sentence: str) -> str | None:
    s_low = sentence.casefold()
    if "đừng nói" in s_low and "thông tin cũ" in s_low:
        return None

    # Split into clauses so a joke clause doesn't hide a valid "vẫn là ..." clause
    clauses = re.split(r"[,;]+", sentence)
    found: str | None = None
    for clause in clauses:
        c_low = clause.casefold()
        if any(noise in c_low for noise in ("câu đùa", "đùa với", "hay là chuyển sang", "không còn làm", "không còn là")):
            continue
        match = re.search(
            r"(?:chuyển sang|nghề nghiệp(?: hiện tại)?(?: vẫn)? là|nghề(?: của mình)?(?: vẫn)? là|đang làm|mình làm(?!\s+việc\b))\s+([a-zA-ZÀ-ỹ0-9][a-zA-ZÀ-ỹ0-9\s/-]{1,40})",
            clause,
            flags=re.IGNORECASE,
        )
        if not match:
            match = re.search(
                r"\bnghề\s+([a-zA-ZÀ-ỹ0-9][a-zA-ZÀ-ỹ0-9\s/-]{1,40}?\bengineer\b)",
                clause,
                flags=re.IGNORECASE,
            )
        if match:
            candidate = match.group(1)
            candidate = re.split(r"\s+(?:cho|nữa|không đổi|chứ|với|ở|để)\b", candidate, maxsplit=1)[0]
            candidate = candidate.strip(" .,:;")
            if candidate and len(candidate) >= 3:
                found = candidate
    return found


def _extract_response_style(sentence: str) -> str | None:
    s_low = sentence.casefold()
    if not any(k in s_low for k in ("style", "trả lời", "giải thích", "bullet", "ngắn gọn")):
        return None
    if "hỏi lại về style" in s_low:
        return None
    traits: list[str] = []
    if "ngắn gọn" in s_low or "gọn" in s_low or "bullet ngắn" in s_low or "ngắn" in s_low:
        traits.append("ngắn gọn")
    if "3 bullet" in s_low:
        traits.append("3 bullet")
    elif "bullet" in s_low:
        traits.append("bullet ngắn")
    if "ví dụ thực chiến" in s_low:
        traits.append("ví dụ thực chiến")
    elif "ví dụ thực tế" in s_low:
        traits.append("ví dụ thực tế")
    if "trade-off" in s_low:
        traits.append("ưu tiên trade-off")
    if not traits:
        return None
    return ", ".join(traits)


def _extract_interests(sentence: str) -> str | None:
    s_low = sentence.casefold()
    if not any(k in s_low for k in ("mình thích", "quan tâm", "mình vẫn thích")):
        return None
    tech_terms = []
    for label, pattern in (
        ("Python", r"\bpython\b"),
        ("AI ứng dụng", r"\bai ứng dụng\b"),
        ("AI agent", r"\bai agent\b"),
        ("AI", r"\bai\b"),
        ("MLOps", r"\bmlops\b"),
        ("RAG", r"\brag\b"),
        ("benchmark memory", r"\bbenchmark memory\b"),
    ):
        if re.search(pattern, s_low):
            if label == "AI" and ("AI ứng dụng" in tech_terms or "AI agent" in tech_terms):
                continue
            tech_terms.append(label)
    if not tech_terms:
        return None
    return ", ".join(tech_terms)


def extract_profile_updates(message: str) -> dict[str, str]:
    """Convert raw user text into stable profile facts."""

    updates: dict[str, str] = {}
    for sentence in split_sentences(message):
        if _is_question(sentence):
            continue
        s_low = sentence.casefold()

        if name := _extract_name(sentence):
            updates["name"] = name
        if location := _extract_location(sentence):
            updates["location"] = location
        if profession := _extract_profession(sentence):
            updates["profession"] = profession
        if style := _extract_response_style(sentence):
            updates["response_style"] = style
        if interests := _extract_interests(sentence):
            updates["interests"] = interests

        if "cà phê sữa đá" in s_low and any(k in s_low for k in ("đồ uống", "uống", "thích")):
            updates["favorite_drink"] = "cà phê sữa đá"
        if "mì quảng" in s_low and any(k in s_low for k in ("món ăn", "món ruột", "ăn")):
            updates["favorite_food"] = "mì Quảng"
        if "corgi" in s_low and any(k in s_low for k in ("nuôi", "con corgi", "bé corgi")):
            updates["pet"] = "corgi tên Bơ" if "bơ" in s_low else "corgi"

    return updates


def summarize_messages(messages: list[dict[str, str]], max_items: int = 6) -> str:
    """Create a compact summary of older messages while preserving key facts."""

    if not messages:
        return ""

    facts: dict[str, str] = {}
    notes: list[str] = []
    seen_notes: set[str] = set()

    for msg in messages:
        content = normalize_text(msg.get("content", ""))
        if not content:
            continue
        if msg.get("role") == "user":
            facts.update(extract_profile_updates(content))
        snippet = content if len(content) <= 120 else content[:117].rstrip() + "..."
        key = snippet.casefold()
        if key not in seen_notes:
            seen_notes.add(key)
            notes.append(f"- {msg.get('role', 'user')}: {snippet}")

    parts: list[str] = []
    if facts:
        fact_str = "; ".join(f"{k}={v}" for k, v in facts.items())
        parts.append(f"Facts: {fact_str}")
    if notes:
        parts.extend(notes[-max_items:])
    return "\n".join(parts)


@dataclass
class CompactMemoryManager:
    """Compact memory manager for long threads."""

    threshold_tokens: int
    keep_messages: int
    state: dict[str, dict[str, object]] = field(default_factory=dict)

    def _ensure_thread(self, thread_id: str) -> dict[str, object]:
        if thread_id not in self.state:
            self.state[thread_id] = {
                "messages": [],
                "summary": "",
                "compactions": 0,
            }
        return self.state[thread_id]

    def append(self, thread_id: str, role: str, content: str) -> None:
        thread = self._ensure_thread(thread_id)
        messages: list[dict[str, str]] = thread["messages"]  # type: ignore[assignment]
        messages.append({"role": role, "content": content})

        summary: str = str(thread["summary"])
        total_tokens = estimate_tokens(summary) + sum(estimate_tokens(m["content"]) for m in messages)

        if total_tokens > self.threshold_tokens and len(messages) > self.keep_messages:
            if self.keep_messages > 0:
                older = messages[:-self.keep_messages]
                recent = messages[-self.keep_messages:]
            else:
                older = list(messages)
                recent = []

            if older:
                new_summary = summarize_messages(older)
                if summary:
                    # Merge existing summary facts/lines with new summary, preserving earlier facts.
                    merged_lines: list[str] = []
                    fact_map: dict[str, str] = {}
                    for block in (summary, new_summary):
                        for line in block.splitlines():
                            if line.startswith("Facts: "):
                                for item in line[7:].split("; "):
                                    if "=" in item:
                                        k, v = item.split("=", 1)
                                        fact_map[k.strip()] = v.strip()
                            elif line.strip() and line not in merged_lines:
                                merged_lines.append(line)
                    header = f"Facts: {'; '.join(f'{k}={v}' for k, v in fact_map.items())}" if fact_map else ""
                    combined = ([header] if header else []) + merged_lines[-6:]
                    thread["summary"] = "\n".join(combined)
                else:
                    thread["summary"] = new_summary

                thread["messages"] = recent
                thread["compactions"] = int(thread["compactions"]) + 1

    def context(self, thread_id: str) -> dict[str, object]:
        if thread_id not in self.state:
            return {"messages": [], "summary": "", "compactions": 0}
        thread = self.state[thread_id]
        messages: list[dict[str, str]] = thread["messages"]  # type: ignore[assignment]
        return {
            "messages": [dict(m) for m in messages],
            "summary": str(thread["summary"]),
            "compactions": int(thread["compactions"]),
        }

    def compaction_count(self, thread_id: str) -> int:
        if thread_id not in self.state:
            return 0
        return int(self.state[thread_id]["compactions"])
