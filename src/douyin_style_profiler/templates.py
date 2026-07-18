from __future__ import annotations

from difflib import SequenceMatcher
from typing import Any, Dict, Iterable, List

from .schemas import StyleProfile


def build_script_templates(profile: StyleProfile) -> List[Dict[str, Any]]:
    """Build reusable structures while keeping facts and wording as placeholders."""
    return [
        {
            "name": "问题拆解型",
            "hook": "如果你正在遇到【具体问题】，先别急着【常见错误动作】。",
            "beats": ["点出具体场景", "解释一个关键判断", "给出第一步动作", "邀请补充非敏感场景"],
            "cta": "评论区说说你卡在哪一步，后续内容继续拆常见情况。",
        },
        {
            "name": "误区纠正型",
            "hook": "很多人以为【常见误区】，真正要先看的是【判断条件】。",
            "beats": ["抛出误区", "说明为什么容易误判", "给出判断清单", "提醒适用边界"],
            "cta": "收藏这份判断清单，需要时按顺序核对。",
        },
        {
            "name": "场景对比型",
            "hook": "同样是【场景】，这两种处理顺序的结果可能完全不同。",
            "beats": ["展示两个真实或示意场景", "比较关键差异", "总结可复用规则", "给出下一步"],
            "cta": "留言说一个大概阶段，不要提交姓名、金额或个案材料。",
        },
    ]


def audit_generated_script(
    script: str,
    profile: StyleProfile,
    source_texts: Iterable[str] = (),
    *,
    similarity_limit: float = 0.72,
) -> Dict[str, Any]:
    text = " ".join(str(script or "").split()).strip()
    sources = [" ".join(str(item or "").split()).strip() for item in source_texts if str(item or "").strip()]
    max_similarity = max((SequenceMatcher(None, text, source).ratio() for source in sources), default=0.0)
    has_hook = any(mark in text[:80] for mark in ("？", "?", "先别", "很多人", "如果你", "同样是"))
    has_action = any(word in text for word in ("第一步", "先", "接下来", "检查", "核对", "可以"))
    has_cta = any(word in text[-120:] for word in ("评论", "留言", "收藏", "关注", "转发"))
    unsafe_copy = max_similarity >= similarity_limit
    checks = {
        "has_opening_hook": has_hook,
        "has_actionable_step": has_action,
        "has_natural_cta": has_cta,
        "avoids_source_copying": not unsafe_copy,
        "reasonable_length": 80 <= len(text) <= 1200,
    }
    return {
        "passed": all(checks.values()),
        "checks": checks,
        "metrics": {
            "character_count": len(text),
            "max_source_similarity": round(max_similarity, 3),
            "similarity_limit": similarity_limit,
        },
        "warnings": ["脚本与来源样本过于相似，请只保留结构并重新表达。"] if unsafe_copy else [],
        "profile_summary": profile.summary,
    }
