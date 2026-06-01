import json
from pathlib import Path
from typing import Any, Dict, List


def _unique_preserve(items: List[str]) -> List[str]:
    seen = set()
    out = []
    for item in items:
        if item in seen:
            continue
        seen.add(item)
        out.append(item)
    return out


def _extract_expressions(control_law_config: Dict[str, Any]) -> List[str]:
    terms = control_law_config.get("terms", []) if isinstance(control_law_config, dict) else []
    exprs: List[str] = []
    for term in terms:
        if not isinstance(term, dict):
            continue
        expr = term.get("expression")
        if isinstance(expr, str) and expr.strip():
            exprs.append(expr.strip())
            continue
        feature_name = term.get("feature_name")
        if isinstance(feature_name, str) and feature_name.strip():
            exprs.append(feature_name.strip())
    return _unique_preserve(exprs)


def load_structs(structs_path: str) -> Dict[str, Dict[str, Any]]:
    structs: Dict[str, Dict[str, Any]] = {}
    path = Path(structs_path)
    if not path.exists():
        return structs
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                entry = json.loads(line)
            except Exception:
                continue
            struct_id = str(entry.get("struct_id") or entry.get("control_struct_id") or "").strip()
            if not struct_id:
                continue
            structs[struct_id] = entry
    return structs


def build_guidance_expression_map(structs: Dict[str, Dict[str, Any]]) -> Dict[str, List[str]]:
    mapping: Dict[str, List[str]] = {}
    for entry in structs.values():
        control_law_id = str(entry.get("control_law_id") or entry.get("guidance_name") or "").strip()
        if not control_law_id:
            continue
        control_law_config = entry.get("control_law_config") or entry.get("guidance_config") or {}
        exprs = _extract_expressions(control_law_config)
        if not exprs:
            continue
        mapping.setdefault(control_law_id, exprs)
    return mapping


def build_candidates(structs: Dict[str, Dict[str, Any]]) -> List[Dict[str, Any]]:
    candidates: List[Dict[str, Any]] = []
    for struct_id, entry in structs.items():
        control_law_id = str(entry.get("control_law_id") or entry.get("guidance_name") or "").strip()
        coeff = entry.get("coeff")
        lookahead = entry.get("lookahead")
        control_law_config = entry.get("control_law_config") or entry.get("guidance_config") or {}
        exprs = _extract_expressions(control_law_config)
        candidates.append(
            {
                "struct_id": struct_id,
                "control_law_id": control_law_id,
                "coeff": coeff,
                "lookahead": lookahead,
                "expressions": exprs,
            }
        )
    return candidates
