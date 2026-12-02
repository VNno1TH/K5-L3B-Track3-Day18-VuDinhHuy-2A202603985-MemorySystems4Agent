from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from config import LabConfig, load_config
from memory_store import estimate_tokens, extract_profile_updates
from model_provider import build_chat_model


@dataclass
class SessionState:
    messages: list[dict[str, str]] = field(default_factory=list)
    token_usage: int = 0
    prompt_tokens_processed: int = 0


class BaselineAgent:
    """Agent A: within-session memory only (no persistent `User.md`, no compaction)."""

    def __init__(self, config: LabConfig | None = None, force_offline: bool = False) -> None:
        self.config = config or load_config()
        self.force_offline = force_offline
        self.sessions: dict[str, SessionState] = {}

        # (Tuỳ chọn, bonus) bật live mode khi config cho phép, ví dụ:
        # if not force_offline and self.config.live_mode:
        #     self.langchain_agent = self._maybe_build_langchain_agent()
        self.langchain_agent = None

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """Return the agent response and token accounting."""

        if self.langchain_agent is not None and not self.force_offline:
            result = self.langchain_agent.invoke(
                {"messages": [{"role": "user", "content": message}]},
                config={"configurable": {"thread_id": thread_id}},
            )
            reply_text = str(result["messages"][-1].content)
            return {"response": reply_text, "mode": "live"}
        return self._reply_offline(thread_id, message)

    def token_usage(self, thread_id: str) -> int:
        session = self.sessions.get(thread_id)
        return session.token_usage if session else 0

    def prompt_token_usage(self, thread_id: str) -> int:
        session = self.sessions.get(thread_id)
        return session.prompt_tokens_processed if session else 0

    def compaction_count(self, thread_id: str) -> int:
        # Baseline has no compact memory.
        return 0

    def memory_file_size(self, user_id: str) -> int:
        # Baseline has no persistent memory file, so memory growth is always 0.
        return 0

    def _reply_offline(self, thread_id: str, message: str) -> dict[str, Any]:
        """Deterministic within-thread offline behavior."""

        session = self.sessions.setdefault(thread_id, SessionState())
        session.messages.append({"role": "user", "content": message})

        prompt_tokens = sum(estimate_tokens(m["content"]) for m in session.messages)
        session.prompt_tokens_processed += prompt_tokens

        reply_text = self._generate_within_thread_reply(session.messages, message)
        session.messages.append({"role": "assistant", "content": reply_text})

        turn_tokens = estimate_tokens(message) + estimate_tokens(reply_text)
        session.token_usage += turn_tokens

        return {
            "response": reply_text,
            "prompt_tokens": prompt_tokens,
            "mode": "offline",
        }

    def _generate_within_thread_reply(self, messages: list[dict[str, str]], message: str) -> str:
        msg_low = message.casefold()
        is_query = msg_low.strip().endswith("?") or any(
            k in msg_low
            for k in ("nhắc lại", "tên gì", "ở đâu", "nghề", "đồ uống", "món ăn", "nuôi", "style", "mối quan tâm")
        )
        if not is_query:
            return "Mình đã ghi nhận trong phiên hiện tại."

        facts: dict[str, str] = {}
        for m in messages[:-1]:
            if m.get("role") == "user":
                facts.update(extract_profile_updates(m.get("content", "")))

        if not facts:
            return "Mình chưa có thông tin đó trong phiên hiện tại."

        parts: list[str] = []
        if "name" in facts and ("tên" in msg_low or "là ai" in msg_low or "tóm tắt" in msg_low):
            parts.append(f"Tên: {facts['name']}")
        if "location" in facts and any(k in msg_low for k in ("ở đâu", "nơi ở", "còn ở", "sống ở", "đang sống", "nơi mình")):
            parts.append(f"Nơi ở: {facts['location']}")
        if "profession" in facts and ("nghề" in msg_low or "làm gì" in msg_low or "tóm tắt" in msg_low):
            parts.append(f"Nghề nghiệp: {facts['profession']}")
        if "response_style" in facts and ("style" in msg_low or "kiểu trả lời" in msg_low):
            parts.append(f"Style: {facts['response_style']}")
        if "favorite_drink" in facts and ("đồ uống" in msg_low or "uống" in msg_low):
            parts.append(f"Đồ uống yêu thích: {facts['favorite_drink']}")
        if "favorite_food" in facts and ("món ăn" in msg_low or "ăn" in msg_low):
            parts.append(f"Món ăn yêu thích: {facts['favorite_food']}")
        if "pet" in facts and ("nuôi" in msg_low or "con gì" in msg_low):
            parts.append(f"Thú cưng: {facts['pet']}")
        if "interests" in facts and ("quan tâm" in msg_low or "tóm tắt" in msg_low):
            parts.append(f"Mối quan tâm: {facts['interests']}")

        if parts:
            return "; ".join(parts) + "."
        return "Mình chưa có thông tin đó trong phiên hiện tại."

    def _maybe_build_langchain_agent(self):
        """TUỲ CHỌN (bonus live mode) — bỏ qua được nếu chỉ làm offline."""

        raise NotImplementedError
