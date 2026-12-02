from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from config import LabConfig, load_config
from memory_store import CompactMemoryManager, UserProfileStore, estimate_tokens, extract_profile_updates
from model_provider import build_chat_model


@dataclass
class AgentContext:
    user_id: str
    memory_path: str


class AdvancedAgent:
    """Agent B: within-session + persistent `User.md` + compact memory."""

    def __init__(self, config: LabConfig | None = None, force_offline: bool = False) -> None:
        self.config = config or load_config()
        self.force_offline = force_offline
        self.profile_store = UserProfileStore(self.config.state_dir / "profiles")
        self.compact_memory = CompactMemoryManager(
            threshold_tokens=self.config.compact_threshold_tokens,
            keep_messages=self.config.compact_keep_messages,
        )
        self.thread_tokens: dict[str, int] = {}
        self.thread_prompt_tokens: dict[str, int] = {}
        self._thread_keys: dict[str, list[str]] = {}

        # (Tuỳ chọn, bonus) bật live mode khi config cho phép, ví dụ:
        # if not force_offline and self.config.live_mode:
        #     self.langchain_agent = self._maybe_build_langchain_agent()
        self.langchain_agent = None

    def _thread_key(self, user_id: str, thread_id: str) -> str:
        key = f"{user_id}::{thread_id}"
        keys = self._thread_keys.setdefault(thread_id, [])
        if key not in keys:
            keys.append(key)
        return key

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """Route between offline mode and live mode."""

        if self.langchain_agent is not None and not self.force_offline:
            result = self.langchain_agent.invoke(
                {"messages": [{"role": "user", "content": message}]},
                config={"configurable": {"thread_id": self._thread_key(user_id, thread_id)}},
            )
            reply_text = str(result["messages"][-1].content)
            return {"response": reply_text, "mode": "live"}
        return self._reply_offline(user_id, thread_id, message)

    def token_usage(self, thread_id: str) -> int:
        keys = self._thread_keys.get(thread_id, [])
        return sum(self.thread_tokens.get(k, 0) for k in keys)

    def prompt_token_usage(self, thread_id: str) -> int:
        keys = self._thread_keys.get(thread_id, [])
        return sum(self.thread_prompt_tokens.get(k, 0) for k in keys)

    def memory_file_size(self, user_id: str) -> int:
        return self.profile_store.file_size(user_id)

    def compaction_count(self, thread_id: str) -> int:
        keys = self._thread_keys.get(thread_id, [])
        return sum(self.compact_memory.compaction_count(k) for k in keys)

    def _reply_offline(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """Deterministic advanced path using 3-layer memory."""

        key = self._thread_key(user_id, thread_id)

        # 1-2. Extract stable facts and persist to User.md
        updates = extract_profile_updates(message)
        if updates:
            self.profile_store.upsert_facts(user_id, updates)

        # 3. Append user message into compact memory
        self.compact_memory.append(key, "user", message)

        # 4. Estimate prompt context tokens (User.md + summary + recent messages)
        prompt_tokens = self._estimate_prompt_context_tokens(user_id, key)
        self.thread_prompt_tokens[key] = self.thread_prompt_tokens.get(key, 0) + prompt_tokens

        # 5. Generate deterministic response from persisted memory + context
        reply_text = self._offline_response(user_id, key, message, updates)

        # 6. Append assistant reply and update token counters
        self.compact_memory.append(key, "assistant", reply_text)
        turn_tokens = estimate_tokens(message) + estimate_tokens(reply_text)
        self.thread_tokens[key] = self.thread_tokens.get(key, 0) + turn_tokens

        return {
            "response": reply_text,
            "prompt_tokens": prompt_tokens,
            "mode": "offline",
        }

    def _estimate_prompt_context_tokens(self, user_id: str, thread_key: str) -> int:
        """Estimate the context carried into one turn (profile + summary + recent)."""

        profile_text = self.profile_store.read_text(user_id)
        ctx = self.compact_memory.context(thread_key)
        summary = str(ctx.get("summary", ""))
        messages: list[dict[str, str]] = ctx.get("messages", [])  # type: ignore[assignment]
        recent_tokens = sum(estimate_tokens(m.get("content", "")) for m in messages)
        return estimate_tokens(profile_text) + estimate_tokens(summary) + recent_tokens

    def _offline_response(
        self,
        user_id: str,
        thread_key: str,
        message: str,
        updates: dict[str, str] | None = None,
    ) -> str:
        """Return a deterministic answer using persisted memory."""

        msg_low = message.casefold().strip()
        is_query = msg_low.endswith("?") or any(
            k in msg_low
            for k in (
                "nhắc lại",
                "nhắc giúp",
                "tên gì",
                "ở đâu",
                "nơi ở",
                "nghề",
                "làm gì",
                "style",
                "kiểu trả lời",
                "đồ uống",
                "món ăn",
                "nuôi",
                "con gì",
                "quan tâm",
                "tóm tắt",
                "là ai",
            )
        )
        if not is_query:
            if updates:
                return "Mình đã cập nhật hồ sơ và ghi nhận thông tin."
            return "Mình đã ghi nhận."

        facts = self.profile_store.read_facts(user_id)
        if not facts:
            return "Mình chưa có thông tin đó trong hồ sơ."

        parts: list[str] = []
        if "name" in facts and any(k in msg_low for k in ("tên", "là ai", "tóm tắt")):
            parts.append(f"Tên: {facts['name']}")
        if "location" in facts and any(k in msg_low for k in ("ở đâu", "nơi ở", "còn ở", "sống ở", "đang sống", "nơi mình")):
            parts.append(f"Nơi ở hiện tại: {facts['location']}")
        if "profession" in facts and any(k in msg_low for k in ("nghề", "làm gì", "tóm tắt")):
            parts.append(f"Nghề nghiệp hiện tại: {facts['profession']}")
        if "response_style" in facts and any(k in msg_low for k in ("style", "kiểu trả lời")):
            parts.append(f"Style trả lời: {facts['response_style']}")
        if "interests" in facts and any(k in msg_low for k in ("quan tâm", "tóm tắt")):
            parts.append(f"Mối quan tâm: {facts['interests']}")
        if "favorite_drink" in facts and any(k in msg_low for k in ("đồ uống", "uống")):
            parts.append(f"Đồ uống yêu thích: {facts['favorite_drink']}")
        if "favorite_food" in facts and any(k in msg_low for k in ("món ăn", "ăn")):
            parts.append(f"Món ăn yêu thích: {facts['favorite_food']}")
        if "pet" in facts and any(k in msg_low for k in ("nuôi", "con gì")):
            parts.append(f"Thú cưng: {facts['pet']}")

        if parts:
            return "; ".join(parts) + "."
        return "Mình chưa có thông tin đó trong hồ sơ."

    def _maybe_build_langchain_agent(self):
        """TUỲ CHỌN (bonus live mode) — bỏ qua được nếu chỉ làm offline."""

        raise NotImplementedError
