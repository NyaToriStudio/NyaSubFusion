"""OpenAI 兼容接口（OpenAI / DeepSeek / 阿里百炼 / OpenRouter / 各类中转 / 本地 Ollama）。

每次请求按内容哈希缓存在项目的 llm_cache/ 里：中断重跑、或上游没变时不会重复花钱。
"""
import base64
import hashlib
import json
import re
import time
from pathlib import Path

from ..core import usage as usage_mod
from ..core.store import digest, load_json, save_json
from ..env import cache_valid, check_cancel, current_op, log, op_stage


class FatalLLMError(RuntimeError):
    """重试耗尽或不可恢复的接口配置/鉴权/模型错误。status：接口返回的状态码。"""
    status = None


_VISION_UNSUPPORTED_TOKENS = (
    "image", "vision", "multimodal", "multi-modal", "media", "picture", "photo",
    "image_url", "input_image", "content must be a string", "expected string",
    "不支持图", "视觉", "图片",
)
_MODEL_ROUTING_ERR_TOKENS = (
    "model is not supported", "model_not_found", "does not exist", "unknown model",
    "no endpoints found", "channel", "upstream", "account",
)


def is_vision_unsupported_error(err: BaseException) -> bool:
    """判断首包 400/415/422 是否确系“纯文本模型不支持输入图片”（而非网关节点抽风、模型名错误或账号不支持该模型）。"""
    status = getattr(err, "status", None)
    if status not in (400, 415, 422):
        return False
    low = str(err).lower()
    if any(t in low for t in _MODEL_ROUTING_ERR_TOKENS) and not any(t in low for t in ("image", "vision", "multimodal", "不支持图", "图片")):
        return False
    return any(t in low for t in _VISION_UNSUPPORTED_TOKENS)


class LLM:
    def __init__(self, cfg, vision=False, cache_dir=None, effort="", purpose="", no_cache=False,
                 timeout=None, max_retries=None):
        """effort：思考程度（请求里的 reasoning_effort，比如 low / medium / high），空 = 不设、用接口默认。
        purpose：用哪个接口（translate / organize / vision / listen），空 = 按 vision 选翻译或视觉复核的接口。
        no_cache：为 True 时不读取已有缓存（仍记录用量，用于审校页主动重译）。
        timeout / max_retries：可选覆盖配置里的单次超时和重试次数（交互式单条操作可设更短，避免久等）。"""
        c = cfg.llm
        self.c = c
        in_op = current_op() is not None
        self.timeout = float((min(float(c.timeout), 90.0) if in_op else c.timeout) if timeout is None else timeout)
        self.max_retries = int((min(int(c.max_retries), 1) if in_op else c.max_retries) if max_retries is None else max_retries)
        self.effort = (effort or "").strip()
        self.purpose = purpose or ("vision" if vision else "translate")
        self.no_cache = bool(no_cache)
        ep = cfg.endpoint(self.purpose)
        self.kind = ep.get("kind") or "openai"
        self.provider = ep.get("name") or ""
        self.command = ep.get("command") or ""
        self.model = ep["model"]
        self.client = None
        if self.kind == "openai":
            from openai import OpenAI

            if not ep["key"] or not self.model or not ep["base_url"]:
                raise RuntimeError("没有配置大模型接口：请在「设置」里添加接口并设置 API Key（或在配置的 [llm] 里填 base_url / model）")
            # 关闭 OpenAI SDK 内部默认重试（max_retries=2），由外层循环统一控时、检查取消并回报进度
            self.client = OpenAI(base_url=ep["base_url"], api_key=ep["key"], timeout=self.timeout, max_retries=0)
        elif self.kind in ("agy", "codex"):
            if not self.model:
                raise RuntimeError(f"本机 CLI（{self.kind}）没有配置模型名：请在「设置」里选择或填写模型")
        else:
            raise RuntimeError(f"不支持的大模型接口类型：{self.kind}")
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self.proj_dir = self.cache_dir.parent if self.cache_dir and self.cache_dir.name == "llm_cache" else None
        self.usage = None  # 最近一次真正发出去的请求的用量（读缓存时是 None）

    def chat_json(self, system, user, images=None, audio=None):
        """images：图片路径，或 {"path", "label"（图前面的说明文字）, "detail"（low / high）}。
        audio：(音频文件, 格式 mp3 / wav)，附在提示词后面（chat/completions 的 input_audio）。"""
        if audio and self.kind not in ("openai", "agy"):
            err = FatalLLMError(f"本机 CLI（{self.kind}）不支持音频输入，请选择 OpenAI 兼容接口或 Antigravity CLI")
            err.status = 415
            raise err
        img_hashes = [hashlib.sha1(Path(p).read_bytes()).hexdigest() if not isinstance(p, dict)
                      else [p.get("label"), hashlib.sha1(Path(p["path"]).read_bytes()).hexdigest(), p.get("detail")]
                      for p in images or []]
        key = digest({"model": self.model, "t": self.c.temperature, "system": system, "user": user, "img": img_hashes,
                      **({"backend": self.kind} if self.kind != "openai" else {}),
                      **({"effort": self.effort} if self.effort else {}),  # 不设思考程度时和以前的缓存一样
                      **({"audio": hashlib.sha1(Path(audio[0]).read_bytes()).hexdigest()} if audio else {})})
        cache = self.cache_dir / f"{key}.json" if self.cache_dir else None
        self.usage = None
        if not self.no_cache and cache and cache_valid(cache):
            usage_mod.record(
                self.proj_dir, purpose=self.purpose, kind=self.kind, provider=self.provider,
                model=self.model, usage=None, cached=True, images=len(images or []), audio=1 if audio else 0,
            )
            return load_json(cache)
        result = self._call(system, user, images, **({"audio": audio} if audio else {}))
        usage_mod.record(
            self.proj_dir, purpose=self.purpose, kind=self.kind, provider=self.provider,
            model=self.model, usage=self.usage, cached=False, images=len(images or []), audio=1 if audio else 0,
        )
        if cache:
            save_json(cache, result)
        return result

    def _call(self, system, user, images, audio=None):
        if self.kind in ("agy", "codex"):
            return self._call_cli(system, user, images, audio=audio)
        content = user
        if images or audio:
            content = [{"type": "text", "text": user}]
            for img in images or []:
                img = img if isinstance(img, dict) else {"path": img}
                if img.get("label"):
                    content.append({"type": "text", "text": img["label"]})
                b64 = base64.b64encode(Path(img["path"]).read_bytes()).decode()
                url = {"url": f"data:image/jpeg;base64,{b64}", **({"detail": img["detail"]} if img.get("detail") else {})}
                content.append({"type": "image_url", "image_url": url})
            if audio:
                b64 = base64.b64encode(Path(audio[0]).read_bytes()).decode()
                content.append({"type": "input_audio", "input_audio": {"data": b64, "format": audio[1]}})
        messages = [{"role": "system", "content": system}, {"role": "user", "content": content}]
        last_err = None
        json_mode = self.c.json_mode
        for attempt in range(self.max_retries + 1):
            check_cancel()  # 翻译 / 复核分很多次请求：每次请求前检查停止按钮
            if attempt == 0:
                op_stage(f"等待模型回复（{self.model}）…")
            else:
                op_stage(f"第 {attempt + 1} 次尝试请求模型（{self.model}）…")
            try:
                kw = {"model": self.model, "messages": messages, "temperature": self.c.temperature}
                if json_mode:
                    kw["response_format"] = {"type": "json_object"}
                if self.effort:
                    kw["reasoning_effort"] = self.effort
                resp = self.client.chat.completions.create(**kw)
                self.usage = resp.usage.model_dump() if getattr(resp, "usage", None) else None
                return parse_json(resp.choices[0].message.content or "")
            except Exception as e:
                last_err = e
                msg = str(e)
                if json_mode and ("response_format" in msg or "json_object" in msg):
                    json_mode = False  # 有些中转不支持 JSON 模式
                    continue
                if self.effort and "reasoning" in msg.lower() and getattr(e, "status_code", None) in (400, 422):
                    log(f"  接口不接受思考程度「{self.effort}」（{msg[:150]}），改为不设")
                    self.effort = ""  # 这个模型不支持，或者没有这一档：后面的请求也不设
                    continue
                status = getattr(e, "status_code", None)
                if status == 402 and "in_flight" not in msg:  # 余额用完了，重试也没用（in_flight：同时在跑的请求预扣太多，等等再试）
                    err = FatalLLMError(f"大模型接口报错（402，账户余额不足，到接口网站充值后再运行）：{msg[:300]}")
                    err.status = status
                    raise err from e
                if status in (401, 403):
                    err = FatalLLMError(f"大模型接口报错（{status}）：{msg[:300]}")
                    err.status = status
                    raise err from e
                if attempt == self.max_retries:
                    if status in (400, 404, 415, 422):
                        retry_note = f"，重试 {self.max_retries} 次后仍失败" if self.max_retries > 0 else ""
                        err = FatalLLMError(f"大模型接口报错（{status}{retry_note}）：{msg[:300]}")
                        err.status = status
                        raise err from e
                    break
                wait = min(60, 3 * 2 ** attempt)
                log(f"  接口调用失败（{msg[:200]}），{wait}s 后重试")
                op_stage(f"接口暂时失败，{wait} 秒后重试（第 {attempt + 2}/{self.max_retries + 1} 次）…")
                for _ in range(wait * 4):
                    check_cancel()
                    time.sleep(0.25)
        raise RuntimeError(f"大模型接口多次失败（{self.model}）：{last_err}")

    def _call_cli(self, system, user, images, audio=None):
        from ..env import Cancelled
        from . import cli_backend

        last_err = None
        for attempt in range(self.max_retries + 1):
            check_cancel()
            if attempt == 0:
                op_stage(f"等待本机 CLI 回复（{self.model}）…")
            else:
                op_stage(f"第 {attempt + 1} 次尝试本机 CLI（{self.model}）…")
            try:
                text, usage = cli_backend.call_cli(
                    self.kind, self.command, self.model, system, user,
                    images=images, audio=audio, effort=self.effort, timeout=self.timeout,
                )
                self.usage = usage
                return parse_json(text or "")
            except Cancelled:
                raise
            except FatalLLMError as e:
                msg = str(e)
                if self.effort and any(w in msg.lower() for w in ("effort", "reasoning")) and e.status in (400, 422):
                    log(f"  本机 CLI 不接受思考程度「{self.effort}」（{msg[:150]}），改为不设")
                    self.effort = ""
                    continue
                raise
            except Exception as e:
                last_err = e
                msg = str(e)
                if attempt == self.max_retries:
                    break
                wait = min(60, 3 * 2 ** attempt)
                log(f"  本机 CLI（{self.kind}）调用失败（{msg[:200]}），{wait}s 后重试")
                op_stage(f"本机 CLI 暂时失败，{wait} 秒后重试（第 {attempt + 2}/{self.max_retries + 1} 次）…")
                for _ in range(wait * 4):
                    check_cancel()
                    time.sleep(0.25)
        raise RuntimeError(f"本机 CLI（{self.kind} / {self.model}）多次失败：{last_err}")


def parse_json(text):
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text)
    # 字幕习惯写的 \N 换行不是合法 JSON 转义，换成 \n
    text = re.sub(r"(?<!\\)((?:\\\\)*)\\N", r"\1\\n", text)
    try:
        return _unescape(json.loads(text))
    except json.JSONDecodeError:
        pass
    m = re.search(r"\{.*\}", text, re.S)
    if m:
        return _unescape(json.loads(m.group(0)))
    raise ValueError(f"返回内容不是 JSON：{text[:300]}")


def _unescape(v):
    """大模型有时把换行符多转义一层（JSON 里写成 \\\\n），解析出来是字面的“\\n”：换回换行。"""
    if isinstance(v, str):
        return re.sub(r"\\[nN]", "\n", v)
    if isinstance(v, list):
        return [_unescape(x) for x in v]
    if isinstance(v, dict):
        return {k: _unescape(x) for k, x in v.items()}
    return v
