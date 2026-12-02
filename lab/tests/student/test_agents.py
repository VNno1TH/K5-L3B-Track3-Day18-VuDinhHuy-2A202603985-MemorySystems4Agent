from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config
from memory_store import CompactMemoryManager, UserProfileStore


def make_config(tmp_path: Path):
    """Build an isolated config pointing `state_dir` to `tmp_path` with low compact threshold."""

    cfg = load_config(Path(__file__).resolve().parents[3])
    return replace(
        cfg,
        state_dir=tmp_path,
        compact_threshold_tokens=180,
        compact_keep_messages=2,
        live_mode=False,
    )


def test_user_markdown_read_write_edit(tmp_path: Path) -> None:
    """Verify `User.md` can be created, updated, edited, and isolated per user."""

    store = UserProfileStore(tmp_path / "profiles")
    assert store.read_text("huy") == ""
    assert store.file_size("huy") == 0

    path = store.write_text("huy", "# User Profile\n- location: Đà Nẵng\n- note: Đà Nẵng\n")
    store.write_text("an", "# User Profile\n- location: Hà Nội\n")

    assert path.exists()
    assert store.edit_text("huy", "Đà Nẵng", "Huế") is True
    assert store.read_text("huy") == "# User Profile\n- location: Huế\n- note: Đà Nẵng\n"
    assert store.edit_text("huy", "không tồn tại", "Sài Gòn") is False
    assert store.read_text("an") == "# User Profile\n- location: Hà Nội\n"
    assert store.file_size("huy") == len(store.read_text("huy").encode("utf-8"))


def test_compact_trigger(tmp_path: Path) -> None:
    """Verify long threads trigger compaction while preserving recent messages and early facts."""

    manager = CompactMemoryManager(threshold_tokens=100, keep_messages=2)
    manager.append("t1", "user", "Mình tên là Vũ Đình Huy.")
    for i in range(10):
        manager.append("t1", "user", f"Ghi chú dài số {i}: " + ("nội dung kỹ thuật " * 12))
    manager.append("t1", "user", "Tin nhắn gần nhất 1")
    manager.append("t1", "assistant", "Tin nhắn gần nhất 2")

    ctx = manager.context("t1")
    assert manager.compaction_count("t1") >= 1
    assert ctx["compactions"] == manager.compaction_count("t1")
    assert ctx["messages"] == [
        {"role": "user", "content": "Tin nhắn gần nhất 1"},
        {"role": "assistant", "content": "Tin nhắn gần nhất 2"},
    ]
    assert "Vũ Đình Huy" in str(ctx["summary"])

    manager.append("t2", "user", "Phiên độc lập")
    assert manager.compaction_count("t2") == 0


def test_cross_session_recall(tmp_path: Path) -> None:
    """Verify advanced recalls across instances/corrections while baseline forgets across threads."""

    cfg = make_config(tmp_path)
    base = BaselineAgent(cfg, force_offline=True)
    base.reply("huy", "old", "Mình tên là Huy và đang ở Đà Nẵng.")
    assert "huy" in base.reply("huy", "old", "Mình tên gì?")["response"].casefold()
    assert "huy" not in base.reply("huy", "new", "Mình tên gì?")["response"].casefold()
    assert base.memory_file_size("huy") == 0

    adv = AdvancedAgent(cfg, force_offline=True)
    adv.reply("huy", "t1", "Mình tên là Huy. Mình đang sống ở Đà Nẵng. Mình làm backend engineer.")
    adv.reply("huy", "t1", "Mình không còn ở Đà Nẵng, giờ chuyển sang sống ở Huế.")
    adv.reply("huy", "t1", "Hà Nội chỉ là nơi đi họp, mình không sống ở đó.")
    adv.reply("huy", "t2", "Mình có sống ở Đà Nẵng không?")

    restarted = AdvancedAgent(cfg, force_offline=True)
    ans = restarted.reply("huy", "t3", "Tên mình và hiện tại mình đang ở đâu?")["response"].casefold()
    assert "huy" in ans and "huế" in ans
    assert "đà nẵng" not in ans and "hà nội" not in ans


def test_compact_reduces_prompt_load_on_long_thread(tmp_path: Path) -> None:
    """Compare prompt load of baseline vs advanced on a long thread."""

    cfg = make_config(tmp_path)
    base = BaselineAgent(cfg, force_offline=True)
    adv = AdvancedAgent(cfg, force_offline=True)

    for i in range(24):
        msg = f"Lượt {i}: " + ("Phân tích hệ thống memory cho AI agent và đánh đổi token. " * 8)
        base.reply("user_long", "long", msg)
        adv.reply("user_long", "long", msg)

    assert adv.compaction_count("long") > 0
    assert 0 < adv.prompt_token_usage("long") < base.prompt_token_usage("long")
