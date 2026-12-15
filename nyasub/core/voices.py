"""作品级跨集声纹库（<series_dir>/voices.json）：存储已确认角色的 CAM++ 512 维单位化声纹质心。

定位：
- 在第一集审校页把 `S1` 确认并改名为「犬塚信乃」后，用户一键录入作品声纹库；
- 后续第 2~13 集开启声纹分离（CAM++）时，聚类出的每个说话人簇质心自动与作品声纹库做保守余弦比对
  （要求相似度 >= 0.56 且领先第二名 >= 0.05），高置信度直接命中角色真名，不再依赖每集重新从头猜人；
- 同一角色在后续剧集再次录入时，按累计时长加权融合并重新 L2 单位化，声纹表征随剧集推进越用越稳。
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from .store import digest, load_json, save_json

SCHEMA_VERSION = 1
MODEL_TAG = "campplus-lm"
EMB_DIM = 512

# 跨集声纹自动认人的保守阈值（WeSpeaker CAM++ LM 余弦相似度）
DEFAULT_MIN_SIM = 0.56
DEFAULT_MIN_MARGIN = 0.05
STRONG_SIM = 0.72
MULTI_CLUSTER_MERGE_SIM = 0.68


def voices_path(series_dir: Path | None) -> Path | None:
    return (Path(series_dir) / "voices.json") if series_dir else None


def _norm_vec(raw) -> list[float] | None:
    try:
        v = np.asarray(raw, dtype=np.float32).reshape(-1)
    except Exception:
        return None
    if v.size != EMB_DIM or not np.isfinite(v).all():
        return None
    n = float(np.linalg.norm(v))
    if n <= 1e-8:
        return None
    v = v / n
    return [round(float(x), 6) for x in v.tolist()]


def _clean_entry(item: dict) -> dict | None:
    if not isinstance(item, dict):
        return None
    name = str(item.get("name") or "").strip()[:32]
    emb = _norm_vec(item.get("embedding"))
    if not name or emb is None:
        return None
    samples = max(1, int(item.get("samples") or 1))
    duration = round(max(0.0, float(item.get("duration") or 0.0)), 2)
    source = str(item.get("source") or "").strip()[:80]
    updated = float(item.get("updated") or time.time())
    return {
        "name": name,
        "embedding": emb,
        "samples": samples,
        "duration": duration,
        "source": source,
        "updated": round(updated, 3),
    }


def load_voices(series_dir: Path | None) -> list[dict]:
    """读取作品声纹库；不存在或损坏时返回空列表。"""
    p = voices_path(series_dir)
    if not p or not p.is_file():
        return []
    raw = load_json(p, {})
    items = raw.get("voices") if isinstance(raw, dict) else (raw if isinstance(raw, list) else [])
    out: list[dict] = []
    seen: set[str] = set()
    for it in items or []:
        c = _clean_entry(it)
        if c and c["name"] not in seen:
            seen.add(c["name"])
            out.append(c)
    return out


def save_voices(series_dir: Path, voices: list[dict]) -> list[dict]:
    """写回规范化后的作品声纹库。"""
    cleaned: list[dict] = []
    seen: set[str] = set()
    for it in voices:
        c = _clean_entry(it)
        if c and c["name"] not in seen:
            seen.add(c["name"])
            cleaned.append(c)
    p = voices_path(series_dir)
    assert p is not None
    p.parent.mkdir(parents=True, exist_ok=True)
    save_json(p, {"version": SCHEMA_VERSION, "model": MODEL_TAG, "voices": cleaned})
    return cleaned


def summarize_voices(voices: list[dict]) -> list[dict]:
    """给前端展示的轻量摘要（不含 512 维浮点数组）。"""
    return [
        {
            "name": v["name"],
            "samples": int(v.get("samples") or 1),
            "duration": round(float(v.get("duration") or 0.0), 1),
            "source": str(v.get("source") or ""),
            "updated": float(v.get("updated") or 0.0),
            "dim": len(v.get("embedding") or []),
        }
        for v in voices
    ]


def voices_digest(series_dir: Path | None) -> str | None:
    """作品声纹库指纹（空库返回 None，不污染无声纹作品的 ASR 缓存指纹）。"""
    vs = load_voices(series_dir)
    if not vs:
        return None
    sig = [[v["name"], [round(x, 4) for x in v["embedding"][:32]], len(v["embedding"])] for v in sorted(vs, key=lambda it: it["name"])]
    return digest(sig)


def _blend_embeddings(v_old: list[float], w_old: float, v_new: list[float], w_new: float) -> list[float]:
    a = np.asarray(v_old, dtype=np.float32)
    b = np.asarray(v_new, dtype=np.float32)
    w1 = max(1.0, float(w_old))
    w2 = max(1.0, float(w_new))
    m = a * w1 + b * w2
    n = float(np.linalg.norm(m))
    if n <= 1e-8:
        m = b
        n = float(np.linalg.norm(m)) or 1.0
    m = m / n
    return [round(float(x), 6) for x in m.tolist()]


def upsert_voice(
    series_dir: Path,
    name: str,
    embedding,
    *,
    samples: int = 1,
    duration: float = 0.0,
    source: str = "",
    mode: str = "merge",
) -> dict:
    """新增或更新一个角色的声纹质心。mode='merge' 时按累计时长与旧声纹加权融合；mode='replace' 直接覆盖。"""
    clean_name = (name or "").strip()[:32]
    if not clean_name:
        raise ValueError("角色名不能为空")
    vec = _norm_vec(embedding)
    if vec is None:
        raise ValueError(f"声纹向量必须是 {EMB_DIM} 维有效浮点向量")

    voices = load_voices(series_dir)
    now = round(time.time(), 3)
    s_new = max(1, int(samples))
    d_new = round(max(0.0, float(duration)), 2)
    src = (source or "").strip()[:80]

    for i, cur in enumerate(voices):
        if cur["name"] == clean_name:
            if mode == "merge":
                w_old = cur["duration"] if cur["duration"] > 0 else float(cur["samples"]) * 2.0
                w_new = d_new if d_new > 0 else float(s_new) * 2.0
                merged_emb = _blend_embeddings(cur["embedding"], w_old, vec, w_new)
                sources = [x.strip() for x in (cur.get("source") or "").split("、") if x.strip()]
                if src and src not in sources:
                    sources.append(src)
                updated_item = {
                    "name": clean_name,
                    "embedding": merged_emb,
                    "samples": cur["samples"] + s_new,
                    "duration": round(cur["duration"] + d_new, 2),
                    "source": "、".join(sources[-5:])[:80],
                    "updated": now,
                }
            else:
                updated_item = {
                    "name": clean_name,
                    "embedding": vec,
                    "samples": s_new,
                    "duration": d_new,
                    "source": src,
                    "updated": now,
                }
            voices[i] = updated_item
            save_voices(series_dir, voices)
            return updated_item

    item = {
        "name": clean_name,
        "embedding": vec,
        "samples": s_new,
        "duration": d_new,
        "source": src,
        "updated": now,
    }
    voices.append(item)
    save_voices(series_dir, voices)
    return item


def rename_voice(series_dir: Path, old_name: str, new_name: str) -> list[dict]:
    """将声纹库中的角色重命名；若目标名已存在，按权重合并两条声纹质心。"""
    old_n = (old_name or "").strip()
    new_n = (new_name or "").strip()[:32]
    if not old_n or not new_n:
        raise ValueError("角色名不能为空")
    voices = load_voices(series_dir)
    idx_old = next((i for i, v in enumerate(voices) if v["name"] == old_n), None)
    if idx_old is None:
        raise KeyError(f"声纹库中没有「{old_n}」")
    if old_n == new_n:
        return voices

    src_item = voices.pop(idx_old)
    idx_new = next((i for i, v in enumerate(voices) if v["name"] == new_n), None)
    now = round(time.time(), 3)
    if idx_new is not None:
        dst = voices[idx_new]
        w_dst = dst["duration"] if dst["duration"] > 0 else float(dst["samples"]) * 2.0
        w_src = src_item["duration"] if src_item["duration"] > 0 else float(src_item["samples"]) * 2.0
        sources = [x.strip() for x in f"{dst.get('source', '')}、{src_item.get('source', '')}".split("、") if x.strip()]
        dedup_src = list(dict.fromkeys(sources))
        voices[idx_new] = {
            "name": new_n,
            "embedding": _blend_embeddings(dst["embedding"], w_dst, src_item["embedding"], w_src),
            "samples": dst["samples"] + src_item["samples"],
            "duration": round(dst["duration"] + src_item["duration"], 2),
            "source": "、".join(dedup_src[-5:])[:80],
            "updated": now,
        }
    else:
        src_item["name"] = new_n
        src_item["updated"] = now
        voices.insert(idx_old, src_item)
    return save_voices(series_dir, voices)


def delete_voice(series_dir: Path, name: str) -> list[dict]:
    """删除声纹库中的指定角色。"""
    target = (name or "").strip()
    voices = [v for v in load_voices(series_dir) if v["name"] != target]
    return save_voices(series_dir, voices)


def match_centroids(
    centroids: dict[str, np.ndarray],
    known_voices: list[dict],
    *,
    min_sim: float = DEFAULT_MIN_SIM,
    min_margin: float = DEFAULT_MIN_MARGIN,
) -> dict[str, tuple[str, float]]:
    """将当前集聚类得到的说话人质心与作品已知声纹库保守匹配。

    返回 {cluster_label: (matched_character_name, cosine_similarity)}。
    护栏：
    - 余弦相似度须 >= min_sim（默认 0.56）；
    - 库内 >= 2 个角色时，第一名须领先第二名 >= min_margin（0.05；若 >= 0.72 放宽至 0.03）；
    - 按相似度从高到低一对一分配，避免两个不同角色被误映到同一人名；
      仅当第二个簇与该角色极高相似（>= 0.68）且无竞争者时才允许合并到同一角色名。
    """
    if not centroids or not known_voices:
        return {}
    valid_known: list[tuple[str, np.ndarray]] = []
    for kv in known_voices:
        vec = _norm_vec(kv.get("embedding"))
        name = str(kv.get("name") or "").strip()
        if name and vec is not None:
            valid_known.append((name, np.asarray(vec, dtype=np.float32)))
    if not valid_known:
        return {}

    k_names = [x[0] for x in valid_known]
    k_mat = np.stack([x[1] for x in valid_known], axis=0)  # (K, 512)

    candidates: list[tuple[float, str, str]] = []
    for lbl, cvec in centroids.items():
        v = np.asarray(cvec, dtype=np.float32).reshape(-1)
        n = float(np.linalg.norm(v))
        if v.size != EMB_DIM or n <= 1e-8 or not np.isfinite(v).all():
            continue
        v = v / n
        sims = k_mat @ v  # (K,)
        order = np.argsort(sims)[::-1]
        best_i = int(order[0])
        best_sim = float(sims[best_i])
        if best_sim < min_sim:
            continue
        if len(order) >= 2:
            second_sim = float(sims[int(order[1])])
            need_margin = 0.03 if best_sim >= STRONG_SIM else min_margin
            if best_sim - second_sim < need_margin:
                continue
        candidates.append((best_sim, lbl, k_names[best_i]))

    candidates.sort(key=lambda x: x[0], reverse=True)
    matched: dict[str, tuple[str, float]] = {}
    used_names: set[str] = set()
    for sim, lbl, name in candidates:
        if lbl in matched:
            continue
        if name in used_names and sim < MULTI_CLUSTER_MERGE_SIM:
            continue
        matched[lbl] = (name, round(sim, 3))
        used_names.add(name)
    return matched
