from __future__ import annotations


_ROLE_DEBUG_LAST: dict[str, str] = {}


# 같은 key의 상태가 이전과 달라졌을 때만 디버그 메시지를 출력하여 중복 로그를 방지
def role_debug(key: str, message: str) -> None:
    """Print role diagnostics only when the state represented by a key changes."""
    if _ROLE_DEBUG_LAST.get(key) != message:
        _ROLE_DEBUG_LAST[key] = message
        print(message)
        