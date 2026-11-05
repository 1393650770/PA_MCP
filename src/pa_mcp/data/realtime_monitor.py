# [AI:BEGIN]
# PA_MCP - 实时监控规则
#
# 规则存 `data/realtime_watch.json`，**不写 DuckDB**：实时检查是分钟级轮询，
# 写主库会和数据管线抢单写者（网关），而且规则本身不需要 SQL 分析能力。
#
# 触发去重靠 last_alert_at + cooldown_minutes：否则每分钟都会重复推同一条。
# [AI:END]

from __future__ import annotations

import json
import os
import threading
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Optional

import structlog

logger = structlog.get_logger(__name__)

_LOCK = threading.RLock()
DEFAULT_COOLDOWN_MINUTES = 30
DEFAULT_PCT_THRESHOLD = 3.0


def _path() -> Path:
    """规则文件与数据库同目录（data/），便于备份与排查。"""
    from pa_mcp.config import get_settings
    db = Path(get_settings().database.path)
    return db.with_name("realtime_watch.json")


def _empty() -> dict[str, Any]:
    return {"updated_at": None, "items": {}}


def load() -> dict[str, Any]:
    path = _path()
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, dict) or not isinstance(data.get("items"), dict):
            return _empty()
        return data
    except FileNotFoundError:
        return _empty()
    except Exception as e:  # noqa: BLE001
        logger.warning("realtime watch load failed", error=str(e)[:160])
        return _empty()


def _save(data: dict[str, Any]) -> None:
    path = _path()
    path.parent.mkdir(parents=True, exist_ok=True)
    data["updated_at"] = datetime.now().isoformat(timespec="seconds")
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    os.replace(tmp, path)


def _key(market: str, symbol: str) -> str:
    return f"{market}:{symbol}"


def add(
    refs: list[Any],
    pct_threshold: float = DEFAULT_PCT_THRESHOLD,
    price_above: float = 0.0,
    price_below: float = 0.0,
    cooldown_minutes: int = DEFAULT_COOLDOWN_MINUTES,
) -> dict[str, Any]:
    """加入/更新监控标的（已存在则更新阈值，不重置冷却）。"""
    with _LOCK:
        data = load()
        items = data["items"]
        added = []
        for ref in refs:
            key = _key(ref.market, ref.symbol)
            item = items.get(key) or {}
            item.update({
                "symbol": ref.symbol,
                "market": ref.market,
                "kind": ref.kind,
                "raw": getattr(ref, "raw", ref.symbol),
                "pct_threshold": float(pct_threshold),
                "price_above": float(price_above) or None,
                "price_below": float(price_below) or None,
                "cooldown_minutes": int(cooldown_minutes),
                "added_at": item.get("added_at")
                or datetime.now().isoformat(timespec="seconds"),
            })
            items[key] = item
            added.append(key)
        _save(data)
        return {"added": added, "total": len(items), "path": str(_path())}


def remove(refs: list[Any]) -> dict[str, Any]:
    with _LOCK:
        data = load()
        removed = []
        for ref in refs:
            key = _key(ref.market, ref.symbol)
            if key in data["items"]:
                data["items"].pop(key)
                removed.append(key)
        _save(data)
        return {"removed": removed, "total": len(data["items"])}


def clear() -> dict[str, Any]:
    with _LOCK:
        _save(_empty())
        return {"cleared": True, "total": 0}


def list_items() -> dict[str, Any]:
    data = load()
    return {"updated_at": data.get("updated_at"),
            "total": len(data.get("items") or {}),
            "items": list((data.get("items") or {}).values())}


def _parse_ts(value: Optional[str]) -> Optional[datetime]:
    if not value:
        return None
    try:
        return datetime.fromisoformat(value)
    except ValueError:
        return None


def check(quotes: list[dict], missing: Optional[list[str]] = None,
          now: Optional[datetime] = None) -> dict[str, Any]:
    """对照规则检查一批行情，返回本次应推送的触发项。

    冷却内的触发不会重复返回（但会在 cooling_down 里计数）。
    """
    now = now or datetime.now()
    quote_map = {_key(q.get("market", ""), str(q.get("symbol", ""))): q
                 for q in quotes}

    with _LOCK:
        data = load()
        items = data.get("items") or {}
        if not items:
            return {"checked": 0, "triggered": [], "cooling_down": 0,
                    "missing": missing or [], "has_alert": False,
                    "note": "监控列表为空，先 add"}

        triggered: list[dict] = []
        cooling = 0
        absent: list[str] = []

        for key, item in items.items():
            q = quote_map.get(key)
            if not q:
                absent.append(key)
                continue

            price = q.get("price")
            pct = q.get("change_pct")
            reasons: list[str] = []
            if price is None:
                absent.append(key)
                continue

            threshold = float(item.get("pct_threshold")
                              or DEFAULT_PCT_THRESHOLD)
            if pct is not None and abs(float(pct)) >= threshold:
                word = "涨" if float(pct) > 0 else "跌"
                reasons.append(f"{word}幅 {float(pct):+.2f}% 触发 ±{threshold:g}%")
            above = item.get("price_above")
            if above and float(price) >= float(above):
                reasons.append(f"价格 {price} 上破 {above}")
            below = item.get("price_below")
            if below and float(price) <= float(below):
                reasons.append(f"价格 {price} 下破 {below}")

            if not reasons:
                continue

            cooldown = int(item.get("cooldown_minutes")
                           or DEFAULT_COOLDOWN_MINUTES)
            last = _parse_ts(item.get("last_alert_at"))
            if last and now - last < timedelta(minutes=cooldown):
                cooling += 1
                continue

            item["last_alert_at"] = now.isoformat(timespec="seconds")
            item["last_reason"] = "；".join(reasons)
            triggered.append({
                "key": key,
                "symbol": item.get("symbol"),
                "market": item.get("market"),
                "name": q.get("name"),
                "price": price,
                "change_pct": pct,
                "reason": "；".join(reasons),
                "source": q.get("source"),
                "ts": q.get("ts"),
            })

        if triggered:
            _save(data)

        return {
            "checked": len(items),
            "triggered": triggered,
            "cooling_down": cooling,
            "missing": (missing or []) + absent,
            "has_alert": bool(triggered),
            "as_of": now.isoformat(timespec="seconds"),
        }
