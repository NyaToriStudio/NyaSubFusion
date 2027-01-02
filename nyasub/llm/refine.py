"""视觉大模型复核画面字：纠正 OCR 错字、补全框不全的字、补出本地漏掉的字，并判断是不是实物上本来就有的字（招牌、包装…）。

做法：在画面字出现的时刻从原视频截一帧干净的画面（不画框、不附本地结果），让模型自己找出画面上所有的字，
框出位置、转写、判断类型；程序再按位置和本地 OCR 的结果对上——时间用本地的，字、类型、位置用模型的。
- 本地把一个标题切成几块的：几块对到模型的同一块字上，合成一条。
- 模型读到、本地完全没找到的（花字标题、手写招牌）：按模型的框补一条，回原视频前后找它什么时候出现、消失。
- 两边读得差很多的、字很小的、模型没读到的：从原视频按原分辨率截这一块的特写，再问一次。
- 本地找到了字的位置、但一个字也没认出来的地方（书法片名常这样）：附近没有别的要复核的画面时刻，就单独看那一帧，
  只补在那块地方读到的字。
不把本地结果给模型：给了它会顺着本地的框和错字走（框不全，补全时读错）。"""
import os
import re
import shutil
import threading
import unicodedata
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from difflib import SequenceMatcher

from ..env import Cancelled, check_cancel, log, progress
from ..textutil import covered, full_sim, norm, sim

_CJK = re.compile(r"[぀-ヿ㐀-鿿가-힯]")


def refine_workers(cfg, llm):
    """视觉复核并发数：OpenAI 兼容接口按配置并发；本机 CLI 单会话顺序执行，固定为 1。"""
    if getattr(llm, "kind", "openai") != "openai":
        return 1
    return max(1, min(16, int(getattr(cfg.ocr, "refine_concurrency", 4) or 1)))


def parallel_map(items, fn, workers, on_done=None):
    """按原顺序并发执行 fn(item)，支持用户取消，任意任务抛错立即停止其余排队任务。"""
    items = list(items)
    if not items:
        return []
    workers = max(1, min(int(workers or 1), len(items)))
    if workers <= 1:
        out = []
        for i, item in enumerate(items):
            check_cancel()
            res = fn(item)
            out.append(res)
            if on_done:
                on_done(i, res)
        return out

    from .. import env

    check_cancel()
    user = env.cancel_event()
    fresh = env.fresh()
    stage = env.current_stage()
    stop = threading.Event()
    out = [None] * len(items)

    def run(item):
        env.set_cancel(stop)
        env.set_fresh(fresh)
        # env._local.stage_lines 是普通 list，仅继承 stage 名称打标实时日志，避免多线程写同一列表
        if stage:
            env._local.stage = stage
        return fn(item)

    pool = ThreadPoolExecutor(max_workers=workers)
    futs = {pool.submit(run, item): i for i, item in enumerate(items)}
    try:
        pending = set(futs)
        while pending:
            if user is not None and user.is_set():
                raise Cancelled()
            done, pending = wait(pending, timeout=0.25, return_when=FIRST_COMPLETED)
            for f in done:
                idx = futs[f]
                res = f.result()
                out[idx] = res
                if on_done:
                    on_done(idx, res)
    except BaseException:
        stop.set()
        pool.shutdown(wait=False, cancel_futures=True)
        raise
    pool.shutdown(wait=True)
    return out

_KINDS = """   - "caption"：节目后期叠加在画面上的字，比如采访台词字幕、人名条、地名、说明文字、标题、资料来源、片尾字幕。
     特征：浮在画面最上层，字体规整清晰，通常有描边或阴影，横平竖直，不随镜头透视变形，不受画面光影影响。
   - "scene"：拍摄到的实物上本来就有的字，比如招牌、海报、地图、古文书、日历、商品包装和瓶子上的标签、手写的纸、车身文字和车牌、书脊。
     特征：印在、写在、挂在画面里的物体上，跟随物体有透视或弯曲，受光照、景深、反光影响，字体五花八门。"""

READ_SYSTEM = f"""你是影视节目的画面文字校对员。给你视频里的一帧画面，找出画面上所有能读出来的文字，每一块一条。
分块边界（重要）：
- 画面不同位置各自独立的文字（例如两个人分处不同位置的对话台词、上方/旁边的人名条与下方的说话字幕、画面多处不同的说明标签或招牌）必须各自单独输出一条 item，绝不能合并成一条；
- 只有确实属于同一个标题、同一句字幕或同一组排版块内部的多行/多列文字，才合在一条 item 里。
对每一块：
1. text：严格逐字忠实转写画面实际印出的每一个字（这是逐字 OCR，绝非语句润色或看图说话）：
   - 只看文字笔画本身（严禁看背景景物猜字）：必须逐一依据字形的偏旁、部首与交叉笔画转写，严禁根据背景画面里的景物或氛围（如枫叶、樱花、雪景、器物、建筑）联想或替换成应景字；
   - 排除非文字几何纹理：屋顶瓦片、窗格、格栅、栏杆、竹帘、树枝等规律排列的明暗几何纹路不是文字，切勿当作文字笔画转写；
   - 方言、口语省略助词（如省略了「と」「は」「を」等）、特殊词尾、异体字、浊点/半浊点甚至原画面错别字，都必须按画面真实笔画一字不差原样照抄，严禁按标准语语法习惯自行补字或改字；
   - 同一块内的多行或多列文字（含上下、左右错位排版的艺术字标题）：按该语言与当前版面自然的阅读顺序，先把当前行/当前列从头到尾完整读完，再接下一行/下一列，行/列之间用 " / " 分隔；不要因相邻行/列位置错开就中途跨列跳读，也不要漏掉行尾/列尾或夹在两列之间的连接小字；
   - 笔画被遮挡、半透明或模糊读不准的块不要输出，绝不强行猜测；汉字旁标读音的小字（振假名）不要转写，也不单独算一块。
2. kind：这块字是哪一类——
{_KINDS}
3. bbox：这块字在画面上的范围 [x0, y0, x1, y1]，按画面宽高归一到 0~1000（左上角是 0,0，右下角是 1000,1000），把每个字的笔画完整包进去。
输出 JSON：{{"items": [{{"text": "原文", "kind": "caption", "bbox": [x0, y0, x1, y1]}}, ...]}}；画面上没有字就输出 {{"items": []}}。"""

RECHECK_SYSTEM = """你是影视节目的画面文字校对员。给你视频画面里一处文字的高清特写（四周多截了一圈背景；若该字在画面上静止停留较久，会同时给你同一位置前段、后段两个时刻的特写）。
这处文字在整帧画面上的类型已经确定，你只需核对高清笔画，严格逐字忠实转写特写中间那一块文字（一行或几行字幕、一列或几列竖排字、一个标题、招牌上的一组字），每一个字都要照画面真实笔画转写；边上露出来的别处无关文字不要写。
- 只看真实笔画结构（严禁看背景景物猜字）：必须逐一核对字形的偏旁、部首与交叉笔画，严禁根据背景里的景物（如红叶、樱花、雪景、器物、建筑）联想猜字；屋顶瓦片、格栅、栏杆、树枝等重复几何纹理不是文字；
- 逐字忠实印字（严禁语法脑补）：方言、口语省略助词（如不带「と」「は」「を」）、特殊词尾、异体字、浊点都必须 100% 照图上真实笔画原样转写，严禁按标准语语法自行补字或改写成常见词；
- 若同时给了前段、后段两个时刻的特写：静态画面字在两帧中位置固定不动，而背后的树叶、水波、人群或光影可能移动变化；请对照两帧排除背景花纹与光斑干扰，按笔画最清晰完整的一帧转写；
- 若附有多个候选（本地识别与整帧识别结果，或同框子块结果）：候选排列顺序不分优先级；当各候选字形结构不同（非形近字）时，必须逐笔比对图像中的偏旁部首与真实笔画，哪个与画面笔画一致就写哪个；若所有候选都对不上真实笔画、或字迹模糊/被遮挡看不清，如实输出空字符串，绝不强行二选一或瞎猜；
- 同一块内的多行或多列文字（含错位排版）：按该语言与该版面自然的阅读顺序，先把当前行/列完整读完再接下一行/列，用 " / " 分隔，不要中途跨列跳读或漏掉列尾及两列间的连接小字；
- 振假名（标读音的小字）不要转写；看不清真实笔画就输出空字符串。
输出 JSON：{"text": "原文"}"""

UNSEEN_RECHECK_SYSTEM = f"""你是影视节目的画面文字校对员。给你同一处文字的整帧定位图与高清放大特写：
- 第一张是「整帧画面（红框标出目标位置）」，仅用于观察红框所在物体在全屏中的位置、载体与版面构图（画面别处已识别的其他文字区域可能已涂灰遮挡）；
- 后面一到两张是「红框处的放大特写」（若给了前段、后段两个时刻，供你对照移动背景排除花纹/光斑干扰）。
请结合整帧与特写完成两件事：
1. text：必须且只能看「红框处的放大特写」，严格逐字忠实转写红框中间那一块文字（一行或几行字幕、一列或几列竖排字、一个标题、招牌上的一组字）；严禁抄录整帧参考图上红框以外任何其他位置的文字，特写边上露出来的无关残字也不要写。
   - 只看真实笔画结构（严禁看背景景物猜字）：严禁根据背景里的景物联想猜字；若红框内只是屋顶瓦片、窗格、格栅、栏杆、树枝等重复几何纹理而非真实文字，直接输出空字符串；
   - 逐字忠实印字（严禁语法脑补）：方言、口语省略助词（如不带「と」「は」「を」）、特殊词尾、异体字、浊点都必须 100% 照图上真实笔画原样转写，严禁按标准语语法自行补字或改写成常见词；
   - 同一块内的多行或多列文字（含错位排版）：按该语言与该版面自然的阅读顺序，先把当前行/列完整读完再接下一行/列，用 " / " 分隔，不要中途跨列跳读或漏掉列尾及两列间的连接小字；
   - 振假名（标读音的小字）不要转写；若放大特写内字迹模糊看不清真实笔画，必须输出空字符串，绝不猜测或借用画面别处文字。
2. kind：必须看「整帧画面」中红框所在的位置、载体与全屏版面构图来判断这处文字是哪一类（严禁仅凭局部特写猜测）——
{_KINDS}
输出 JSON：{{"text": "原文", "kind": "caption"}}"""

# 没有原视频（只剩识别时截的特写）时用：一批几张特写，附本地 OCR 参考
VLM_SYSTEM = """你是影视节目的画面文字校对员。会给你若干张截图，每张前面标着「第 n 张」，每张是画面上一处文字及其周围一小圈背景。
各张图互不相关：每张只转写这一张图里的字，不要把别的图上的字写进来。
对每张图做两件事：
1. text：严格按图上真实笔画逐字忠实转写原文（严禁根据背景景物联想猜字；屋顶瓦片、格栅等几何纹理不是文字；方言、口语省略助词、异体字、浊点一律原样照抄，严禁按标准语语法自行补字或改字）。
   同一块内的多行或多列按该语言与版面自然的阅读顺序先把当前行/列完整读完再接下一行/列，用 " / " 分隔，不要跳读或漏掉列尾字。看不清真实笔画就输出空字符串，绝不猜测。
   附带的“本地 OCR 参考”可能有错字、多出噪点字符，也可能少字；请核对图像真实笔画决定。
   汉字上方（竖排是右边）标读音的小字（振假名）不是单独的一行，不要转写。
2. kind：判断这处文字是哪一类——
   - "caption"：节目后期叠加在画面上的字幕，比如采访台词字幕、人名条、地名、说明文字、标题、资料来源、片尾字幕。
     特征：字体规整清晰，通常有描边或阴影，横平竖直，不随镜头透视变形，不受画面光影影响。
   - "scene"：拍摄到的实物上本来就有的字，比如招牌、海报、地图、古文书、日历、商品包装和标签、手写字、车身文字、电视台台标。
     特征：跟随物体有透视或弯曲，受光照、景深、反光影响，字体五花八门。
输出 JSON：{"items": [{"no": 1, "text": "第1张原文", "kind": "caption"}, ...]}，no 是图前面标的编号，数量必须和图片数量一致。"""

MATCH = 0.3        # 两个框重叠部分占小的那个的比例，到这么多算同一处字
SMALL_LINE = 0.035  # 每行字高不到画面高的这么多（720p 约 25 像素）：整帧画面上看不清，截特写再问
RETIME_MAX = 2.0  # 按模型的框找字待了多久时，最多比本地认出的时间往前、往后各放宽这么多秒
TINY_MISS = 0.04   # 本地漏掉的字，框的长边不到画面的这么多（车牌、远处的小标签）：不补
NEAR_T = 1.0       # 模型在某一刻读到、本地这块字前后这么多秒内才有的：是同一块字（本地晚一点 / 早一点认出来）
CROP_MAX_W = 1600  # 特写太宽就缩到这么宽（再宽只是多花 token）


def truncated(vlm, local):
    """复核结果只是本地 OCR 文字的一部分、明显短一截：多半是截图那一帧字还没出全（逐字出现的动画）。"""
    a, b = norm(vlm), norm(local)
    if not (a and len(a) < 0.85 * len(b) and sim(a, b) >= 90):
        return False
    # 少掉的部分只是英文字母、数字这类噪点（“TaJ”）：是本地识别多认了，不是复核截短了
    blocks = SequenceMatcher(None, b, a, autojunk=False).get_matching_blocks()
    kept = {i for x in blocks for i in range(x.a, x.a + x.size)}
    missing = "".join(ch for i, ch in enumerate(b) if i not in kept)
    return len(_CJK.findall(missing)) >= 3  # “一”被认成“―”这种一两个字的差别不算


def _ask_once(llm, group, paths):
    hint = "\n".join(f"第{j + 1}张（本地 OCR 参考）：{e['text_local' if 'text_local' in e else 'text'].replace(chr(10), ' / ')}"
                     for j, e in enumerate(group))
    # 每张图前面标上编号：只靠顺序时模型容易把相邻两张图的字搞混
    images = [{"path": p, "label": f"第 {j + 1} 张"} for j, p in enumerate(paths)]
    res = llm.chat_json(VLM_SYSTEM, f"共 {len(group)} 张图。\n{hint}", images=images)
    got = res.get("items")
    if got is None:
        got = [{"text": t} for t in res.get("texts", [])]
    if len(got) != len(group):
        raise ValueError(f"返回 {len(got)} 条，应为 {len(group)} 条")
    got = [g if isinstance(g, dict) else {"text": g} for g in got]
    nos = [g.get("no") for g in got]
    if sorted(n for n in nos if isinstance(n, int)) == list(range(1, len(group) + 1)):
        got = [dict(g) for g in sorted(got, key=lambda g: g["no"])]  # 按编号对回去（模型输出顺序可能乱）
    return got


def _ask(llm, group, paths):
    got = _ask_once(llm, group, paths)
    for j in borrowed(group, got):
        # 像是串图了：这一张单独再问一次。只有一张图就不可能串，单独问的结果直接用
        # （也可能根本没串：几张图拍的是同一段字、本地识别又认错了，比如片名动画的几帧）
        try:
            again = _ask_once(llm, [group[j]], [paths[j]])[0] if len(group) > 1 else {}
        except Cancelled:  # 停止按钮：不能当成一次普通失败吞掉
            raise
        except Exception:
            again = {}
        if (again.get("text") or "").strip():
            got[j] = again
            log(f"  {group[j]['id']}：和同一批另一张图的字一样、和本地识别对不上，单独重新复核")
        else:
            # 单独问也没认出字：文字保留本地结果；单独问时给的类型没有串图的问题，照用（不然没有类型，招牌上的字会当成字幕去翻译）
            log(f"  {group[j]['id']}：复核结果和同一批另一张图的字一样、和本地识别对不上（串图了），保留本地结果")
            got[j] = {"kind": again["kind"]} if again.get("kind") in ("caption", "scene") else {}
    return got


def _ask_each(llm, group, paths):
    """一批复核失败（返回条数不对、不是 JSON…）时逐条单独问；仍失败项记空字典由上层统一报错中止。"""
    from .client import FatalLLMError

    out = []
    for j in range(len(group)):
        try:
            out.append(_ask_once(llm, [group[j]], [paths[j]])[0])
        except (Cancelled, FatalLLMError):  # 停止按钮 / 接口致命错误：不能当成普通格式错误吞掉
            raise
        except Exception as ex:
            log(f"  {group[j]['id']}：单独复核也失败：{ex}")
            out.append({})
    return out


def borrowed(group, got):
    """同一批里，某张图的复核结果其实是另一张图上的字（模型串图了）：返回这些图的序号。
    判断：结果和别的图的字（本地识别或复核结果）几乎一样，和自己的本地识别却对不上，而两张图本地识别的字本来也不一样。"""
    local = [e.get("text_local", e["text"]) for e in group]
    texts = [(g.get("text") or "").replace(" / ", "\n") for g in got]
    out = []
    for j, t in enumerate(texts):
        mine = norm(local[j])
        # 本地只认出一两个字（或者复核结果里包含本地认出的字）时，复核补全是正常的，不算串图
        if not norm(t) or len(mine) < 3 or mine in norm(t) or sim(t, local[j]) >= 50:
            continue
        for k in range(len(group)):
            if k != j and full_sim(local[j], local[k]) < 50 and max(full_sim(t, local[k]), full_sim(t, texts[k])) >= 85:
                out.append(j)
                break
    return out


def _apply(e, g):
    t = (g.get("text") or "").strip()
    if t:
        e["text"] = t.replace(" / ", "\n")
    if g.get("kind") in ("caption", "scene"):
        e["kind"] = g["kind"]


def _snap_t(e):
    return e["snap_t"] if e.get("snap_t") is not None else (e["start"] + e["end"]) / 2


def _moved(e):
    """真正发生位置移动的字幕：标记为 moving，或框中心显著漂移（排除单帧噪点导致的高度虚大）。"""
    if e.get("moving"):
        return True
    r = e["rect"]
    c = e.get("crop_rect") or r
    cx_r, cy_r = (r[0] + r[2]) / 2, (r[1] + r[3]) / 2
    cx_c, cy_c = (c[0] + c[2]) / 2, (c[1] + c[3]) / 2
    return abs(cx_c - cx_r) > 0.08 or abs(cy_c - cy_r) > 0.08


def box_at(e, t):
    """这处字在 t 秒的画面上的框（0~1）。静态字幕始终以多帧稳健的 rect 为准，避免单帧 snap_rect 噪点污染。"""
    if abs(t - _snap_t(e)) < 0.01:  # 截图那一帧
        if e.get("moving"):
            return e.get("snap_rect") or e.get("crop_rect") or e["rect"]
        return e["rect"]
    if e.get("moving") or not (e["start"] <= t <= e["end"]) or _moved(e):
        return None  # 字挪过的话，别的时刻框不准
    return e["rect"]


# ---------------- 整帧复核 ----------------


_MOMENT_EDGE_PAD = 0.30  # 换句交界处的淡入/淡出安全垫：避免在上一句刚消失或下一句刚显现的过渡帧上共用整帧


def _moment_clear(e, b, m, todo):
    """时刻 m 同一位置不能还叠着另一条字（含换句交界处 ±0.30s 过渡带）：共用临界帧容易读到上一句的淡出残影。"""
    for o in todo:
        if o is e or not (o["start"] - _MOMENT_EDGE_PAD <= m <= o["end"] + _MOMENT_EDGE_PAD) or _together(e, o):
            continue
        ob = box_at(o, m) or o.get("crop_rect") or o["rect"]
        if overlap(b, ob) >= MATCH:
            return False
    return True


def _clean_static_window(e, todo):
    """静态画面字避开同位置前后非同生同灭条目的淡入/淡出交叠（如叠化转场）后的干净在屏区间 (cs, ce)。"""
    s0, e0 = e["start"], e["end"]
    cs, ce = s0, e0
    b = e.get("rect")
    if not b or e0 - s0 < 0.6:
        return cs, ce
    for o in todo or ():
        if o is e or _together(e, o):
            continue
        ob = o.get("crop_rect") or o.get("rect")
        if not ob or overlap(b, ob) < MATCH:
            continue
        if o["start"] < s0 and s0 - _MOMENT_EDGE_PAD <= o["end"] < e0 - 0.25:
            cs = max(cs, min(e0 - 0.15, o["end"] + 0.20))
        elif s0 + 0.25 < o["start"] <= e0 + _MOMENT_EDGE_PAD and o["end"] > e0:
            ce = min(ce, max(s0 + 0.15, o["start"] - 0.20))
    return (cs, ce) if ce > cs + 0.1 else (s0, e0)


def _sample_t(e, todo=()):
    """单条画面字的理想整帧采样时刻：
    - 移动字幕（moving 或框中心漂移）严格锁定原 snap_t 不动（框只在该时刻有效）；
    - 静态画面字若原 snap_t 落在与前后镜头画面字的叠化/换句交叠带内（_moment_clear 为假），自动移入无交叠干净区间的中点。"""
    st = _snap_t(e)
    if e.get("moving") or _moved(e):
        return st
    b = e.get("rect")
    if not b or _moment_clear(e, b, st, todo):
        return st
    cs, ce = _clean_static_window(e, todo)
    if (cs, ce) == (e["start"], e["end"]):
        return st
    return round((cs + ce) / 2, 3)


def _second_static_t(e, t, events):
    """静态长停留画面字（干净区间 >= 1.4s）取与当前帧 t 相隔 >= 0.45s 的第二特写时刻，用于对比排除移动背景干扰；
    移动字幕（moving 或框中心漂移）一律返回 None，严格保持单帧。"""
    if t is None or e.get("moving") or _moved(e):
        return None
    cs, ce = _clean_static_window(e, events)
    span = ce - cs
    if span < 1.4:
        return None
    pad = max(0.20, 0.18 * span)
    t_early, t_late = cs + pad, ce - pad
    raw = t_early if abs(t - t_early) >= abs(t - t_late) else t_late
    t2 = round(min(max(round(raw * 10) / 10, cs + 0.15), ce - 0.15), 3)
    return t2 if abs(t2 - t) >= 0.45 else None


def _moment_inside_safe(e, m, target_t=None, clean_span=None):
    """复用已有时刻 m 时，必须落在 e 已稳定显现的安全区间内（避开首尾淡入/淡出边缘），
    或本身就是 e 算好的理想采样时刻 target_t（保证同生同灭的多行字幕与移动字幕共用同一帧）。"""
    ref_t = e.get("snap_t") if target_t is None else target_t
    if ref_t is not None and abs(m - ref_t) < 0.05:
        return True
    if e.get("moving"):
        return False
    cs, ce = clean_span if clean_span is not None else (e["start"], e["end"])
    dur = ce - cs
    if dur >= 0.6:
        pad = min(0.15, dur * 0.2)
        if m < cs + pad or m > ce - pad:
            return False
    if ref_t is not None and (ref_t - cs) >= 0.5 and m < ref_t - 0.15:
        return False
    return True


def plan_moments(todo):
    """给每处字定一个画面时刻：静态画面字优先取避开淡入/叠化交叠的稳定中段时刻，移动字幕严格保持原截图时刻；
    同生同灭的紧邻多行静态字幕同步移入共同干净时刻（避免一行留在换句交界处、另一行移到中段被拆成两帧）；
    前面已有的时刻里它已稳定在画面上（框对得上、不在首尾过渡边、且同一位置没叠着另一条字）就共用那一帧。
    返回 {时刻: [在这一刻复核的字]}。"""
    moments = {}
    windows = {id(e): _clean_static_window(e, todo) for e in todo}
    targets = {id(e): _sample_t(e, todo) for e in todo}
    for e in todo:
        if e.get("moving") or _moved(e):
            continue
        peers = [
            o for o in todo
            if o is not e and not o.get("moving") and not _moved(o)
            and abs(o["start"] - e["start"]) <= 0.35 and abs(o["end"] - e["end"]) <= 0.35
            and _adjacent_line(e, o)
        ]
        if peers and any(windows[id(p)] != (p["start"], p["end"]) for p in [e, *peers]):
            cs = max(windows[id(x)][0] for x in [e, *peers])
            ce = min(windows[id(x)][1] for x in [e, *peers])
            if ce > cs + 0.1:
                mid = round((cs + ce) / 2, 3)
                for x in [e, *peers]:
                    windows[id(x)] = (cs, ce)
                    targets[id(x)] = mid
    for e in sorted(todo, key=lambda e: (targets[id(e)], e["start"])):
        tgt = targets[id(e)]
        win = windows[id(e)]
        t = next((m for m in moments
                  if _moment_inside_safe(e, m, target_t=tgt, clean_span=win)
                  and (b := box_at(e, m)) is not None and _moment_clear(e, b, m, todo)), None)
        if t is None:
            t = tgt
        moments.setdefault(t, []).append(e)
    return moments


def _box(b):
    """模型给的 0~1000 的框换成 0~1；不像框的返回 None。"""
    try:
        x0, y0, x1, y1 = (min(1.0, max(0.0, float(v) / 1000)) for v in b)
    except (TypeError, ValueError):
        return None
    if x1 - x0 < 0.003 or y1 - y0 < 0.003:
        return None
    return [round(x0, 4), round(y0, 4), round(x1, 4), round(y1, 4)]


def _area(r):
    return max(1e-9, (r[2] - r[0]) * (r[3] - r[1]))


def overlap(a, b):
    """两个框重叠部分占小的那个的比例。"""
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    return ix * iy / min(_area(a), _area(b))


def _inter(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    return ix * iy


def _iou(a, b):
    inter = _inter(a, b)
    return inter / max(1e-9, _area(a) + _area(b) - inter) if inter > 0 else 0.0


def _covered(a, b):
    """框 b 有多少被框 a 盖住。"""
    return _inter(a, b) / _area(b)


def _union(rs):
    return [min(r[0] for r in rs), min(r[1] for r in rs), max(r[2] for r in rs), max(r[3] for r in rs)]


def _together(a, b):
    """两条字在时间上大半重叠（同一个标题被切成几块，几块一起出现、一起消失）。"""
    inter = min(a["end"], b["end"]) - max(a["start"], b["start"])
    return inter >= 0.5 * max(a["end"] - a["start"], b["end"] - b["start"])


EXCLUDE_MARGIN = 0.04  # 模型给的框会偏一点：排除区外扩这么多（占画面宽高的比例）再看


def excluded(b, r):
    """模型读出的这块字在排除区里：中心落在排除区里，或者框的大半落在排除区外扩一圈的范围里
    （台标下面的「私の居場所」实际在排除区里，模型给的框往下偏了 0.04，中心落到了外面）。"""
    cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
    if r[0] <= cx <= r[2] and r[1] <= cy <= r[3]:
        return True
    m = EXCLUDE_MARGIN
    w = min(b[2], r[2] + m) - max(b[0], r[0] - m)
    h = min(b[3], r[3] + m) - max(b[1], r[1] - m)
    return w > 0 and h > 0 and w * h >= 0.5 * _area(b)


def read_items(raw, regions):
    """模型读出的字：框换成 0~1，去掉中心落在排除区（台标、角标）里的、空的。"""
    out = []
    for x in raw.get("items") or []:
        if not isinstance(x, dict):
            continue
        b, text = _box(x.get("bbox")), (x.get("text") or "").strip()
        if not b or not norm(text):
            continue
        if any(g.get("exclude") and excluded(b, g["rect"]) for g in regions):
            continue
        out.append({"text": text.replace(" / ", "\n"), "kind": x.get("kind"), "box": b})
    return out


def _adjacent_line(a, b):
    """两条本地静态画面字同向、同字号、空间紧邻对齐（用于 VLM 多行框轻微漂移时的图文联合归组）。"""
    if bool(a.get("vertical")) != bool(b.get("vertical")):
        return False
    ra, rb = a["rect"], b["rect"]
    if not a.get("vertical"):
        ha, hb = ra[3] - ra[1], rb[3] - rb[1]
        hmax = max(ha, hb, 0.015)
        if abs(ha - hb) > 0.35 * hmax:
            return False
        ov_x = min(ra[2], rb[2]) - max(ra[0], rb[0])
        min_w = min(ra[2] - ra[0], rb[2] - rb[0])
        if min_w <= 0 or ov_x < 0.3 * min_w:
            return False
        vgap = max(ra[1], rb[1]) - min(ra[3], rb[3])
        return -0.5 * min(ha, hb) <= vgap <= 0.8 * hmax
    wa, wb = ra[2] - ra[0], rb[2] - rb[0]
    wmax = max(wa, wb, 0.01)
    if abs(wa - wb) > 0.35 * wmax:
        return False
    ov_y = min(ra[3], rb[3]) - max(ra[1], rb[1])
    min_h = min(ra[3] - ra[1], rb[3] - rb[1])
    if min_h <= 0 or ov_y < 0.3 * min_h:
        return False
    hgap = max(ra[0], rb[0]) - min(ra[2], rb[2])
    return -0.5 * min(wa, wb) <= hgap <= 0.8 * wmax


def _line_matches_vlm(local_text, vlm_lines):
    """本地行文本是否精确命中 VLM 读出的多行中的某一行。"""
    lt = norm(local_text)
    if len(lt) < 2:
        return False
    return any(full_sim(lt, vl) >= 80 or (len(lt) >= 3 and sim(lt, vl) >= 85) for vl in vlm_lines if vl)


def _same_line_tile(a, b, vbox):
    """a 与 b 是否位于 VLM 单行框的同一水平行（或同一竖列）且互不重叠地左右/上下拼接（如草书单行被切成左右两半且左半全认错字）。"""
    if abs(a["start"] - b["start"]) > 0.35 or abs(a["end"] - b["end"]) > 0.35:
        return False
    ra, rb = a["rect"], b["rect"]
    vw, vh = max(1e-6, vbox[2] - vbox[0]), max(1e-6, vbox[3] - vbox[1])
    if not a.get("vertical") and not b.get("vertical"):
        ha, hb = ra[3] - ra[1], rb[3] - rb[1]
        ov_y = min(ra[3], rb[3]) - max(ra[1], rb[1])
        ov_x = min(ra[2], rb[2]) - max(ra[0], rb[0])
        return min(ha, hb) >= 0.6 * vh and ov_y >= 0.6 * min(ha, hb) and ov_x <= 0.1 * min(ra[2] - ra[0], rb[2] - rb[0])
    wa, wb = ra[2] - ra[0], rb[2] - rb[0]
    ov_x = min(ra[2], rb[2]) - max(ra[0], rb[0])
    ov_y = min(ra[3], rb[3]) - max(ra[1], rb[1])
    return min(wa, wb) >= 0.6 * vw and ov_x >= 0.6 * min(wa, wb) and ov_y <= 0.1 * min(ra[3] - ra[1], rb[3] - rb[1])


def _text_relates(et: str, vt: str) -> bool:
    """本地文本 et 是否与大模型文本 vt 存在同源字符/子串关联。"""
    if not et or not vt:
        return True
    if et in vt or vt in et or sim(et, vt) >= 50:
        return True
    cjk_e = set(_CJK.findall(et))
    if cjk_e:
        return bool(cjk_e & set(_CJK.findall(vt)))
    return False


def _bystander_hit(it, e, b, raw_hit):
    """判断落在大模型框范围内的本地框是否只是无关的背景路人字（如飘过十字标题框空白角的移动路旗、或重叠在标题后方的静止商店招牌）：
    1) 该大模型框已命中静止真实本地框时，路过的 moving=True 运动轨迹绝不混入或冒领静止字幕；
    2) 该大模型框已有文字吻合的同源碎片命中时，其余文字毫无关联（>=2 字符）且并非同行左右拼接的静态框（如重叠店招）一律隔离；
    3) 即使本地完全漏检了前景花字标题、仅检出后方一小块高置信（>=0.85）静止店招（IoU < 0.25 且文字零关联），也不让店招冒领标题时间。"""
    if e.get("prefiltered"):
        return False
    static_peers = [x[2] for x in raw_hit if not x[2].get("prefiltered") and not x[2].get("moving")]
    if e.get("moving") and static_peers:
        return True
    vt = _fold(it.get("text") or "")
    et = _fold(e.get("text") or "")
    if len(et) < 2 or not vt or _text_relates(et, vt):
        return False
    text_peers = [
        x for x in static_peers
        if x["id"] != e["id"] and _fold(x.get("text") or "") and _text_relates(_fold(x.get("text") or ""), vt)
    ]
    if text_peers:
        if any(_same_line_tile(e, x, it["box"]) for x in text_peers):
            return False
        return True
    if _iou(it["box"], b) < 0.25 and e.get("score", 0) >= 0.85:
        return True
    return False


def match_moment(items, visible, mine):
    """一帧上模型读出的字和本地的字按位置对上。
    visible：[(这一刻在画面上的本地字, 它这一刻的框)]（包括不在这一刻复核的，免得当成漏检）；mine：这一刻复核的字的 id。
    返回 (groups, misses)：groups = [(合成一条的本地字（第一条留下）, 对上的模型字)]（没对上模型字的组，模型字为空），
    misses = 和本地哪条都对不上的模型字。
    每块模型字按实际交集面积归属于真实文本（或已合并的同组多行），避免极小的振假名以 overlap=1.0 截胡主字幕；
    动静属性严格隔离（路过的移动背景字不与静止字混组或冒领静止标题），角落里文字完全无关的背景小框也不并入；
    几条一起出现的同源本地碎片都是和同一块模型字重叠最多（被切开的标题），合成一条借起止时间；
    VLM 多行框发生轻微偏移导致另一行本地字落单时，按“严格同生同灭 + 同向紧邻 + 行文本命中”做图文联合归组。"""
    raw_hits = [[(overlap(it["box"], b), _iou(it["box"], b), e, b) for e, b in visible] for it in items]
    raw_hits = [[x for x in h if x[0] >= MATCH] for h in raw_hits]
    hits = [[x for x in h if not _bystander_hit(it, x[2], x[3], h)] for it, h in zip(items, raw_hits)]
    best = {}  # 本地字 id → ((overlap, iou), 模型字序号)
    for k, h in enumerate(hits):
        for o, iou, e, _ in h:
            score = (o, iou)
            if e["id"] not in best or score > best[e["id"]][0]:
                best[e["id"]] = (score, k)
    by_id = {e["id"]: e for e, _ in visible}
    groups = []  # [[本地字...], [模型字...], {认领的模型字序号}]
    where = {}
    for i in (i for i in by_id if i in mine):
        e = by_id[i]
        k = best.get(i, (None, None))[1]
        g = next(
            (g for g in groups
             if k is not None and k in g[2]
             and all(bool(e.get("moving")) == bool(x.get("moving")) and _together(e, x) for x in g[0])),
            None,
        )
        if g is None:
            g = [[], [], set() if k is None else {k}]
            groups.append(g)
        g[0].append(e)
        where[i] = g
    misses = []
    for k, (it, h) in enumerate(zip(items, hits)):
        if not h:
            misses.append(it)
            continue
        by_owner = {}  # owner_key -> [is_real, total_inter_area, group_or_None]
        for _, _, e, b in h:
            g = where.get(e["id"])
            key = ("g", id(g)) if g is not None else ("e", e["id"])
            ia = _inter(it["box"], b)
            real = not e.get("prefiltered")
            prev = by_owner.get(key)
            if prev is None:
                by_owner[key] = [real, ia, g]
            else:
                prev[0] = prev[0] or real
                prev[1] += ia
        _, _, winner = max(by_owner.values(), key=lambda x: (x[0], x[1], x[2] is not None))
        if winner is not None:
            winner[1].append(it)
    # 图文联合归组：VLM 多行块轻微偏移导致同行另一条本地字未命中任何 VLM 块（纯孤儿）时，
    # 仅在“严格同生同灭（|Δstart|<=0.35s, |Δend|<=0.35s）+ 空间紧邻对齐 + 行文本命中 VLM 文本”全部成立时归入同组，
    # 既避免 VLM 漂移框撑大第一行，又绝不误并逐行渐显或不同步的对话行。
    absorbed = set()
    for gi, g in enumerate(groups):
        if gi in absorbed or not g[1]:
            continue
        vlm_lines = [norm(ln) for it in g[1] for ln in (it.get("text") or "").split("\n") if norm(ln)]
        if len(vlm_lines) < 2:
            continue
        for gj, g2 in enumerate(groups):
            if gj == gi or gj in absorbed or g2[1] or len(g2[0]) != 1:
                continue
            o = g2[0][0]
            if o.get("prefiltered") or o.get("dropped") or o.get("moving"):
                continue
            if not all(not x.get("moving") and abs(o["start"] - x["start"]) <= 0.35 and abs(o["end"] - x["end"]) <= 0.35
                       for x in g[0]):
                continue
            if not any(_adjacent_line(x, o) for x in g[0]):
                continue
            if _line_matches_vlm(o.get("text") or "", vlm_lines):
                g[0].append(o)
                absorbed.add(gj)
    groups = [g for idx, g in enumerate(groups) if idx not in absorbed]
    return [(sorted(evs, key=lambda e: (e["start"], e["rect"][1])), its) for evs, its, _ in groups], misses


def _reading_order(items, vertical):
    if vertical:
        return sorted(items, key=lambda it: -it["box"][2])
    return sorted(items, key=lambda it: ((it["box"][1] + it["box"][3]) / 2, it["box"][0]))


def _line_px(rect, text, vertical, aspect):
    """每行（竖排是每列）字的大小，按画面高的比例算。"""
    n = max(1, len([ln for ln in text.split("\n") if ln.strip()]))
    return ((rect[2] - rect[0]) * aspect if vertical else rect[3] - rect[1]) / n


def _vlm_expanded(text, local):
    """模型是否补出了本地漏检的字（例如花字标题本地只认出半截、或漏掉一整行）：
    只有在这种情况下，模型的框才比本地 DBNet 框多出真实文字区域；
    本地已认全（包括仅修正错别字/标点）时，本地 DBNet 框就是像素级几何真相。"""
    a, b = _fold(text), _fold(local)
    if not a:
        return False
    if not b:
        return True
    return len(a) > len(b) and covered(a, b) < 0.85


def _clipped(box, text, vertical, aspect):
    """模型的框只框住了字的一部分：按字数算，一个字该有多高（横排：框宽 / 每行字数，乘画面宽高比换成高），
    框里每行的高还不到一半（「回せ回せ回せ」六个字宽 0.22，每个字该高 0.065，模型的框只框了下面 0.019）。
    比本地的框小不算：本地的框常常连着旁边的东西（「とうとう」连着树叶），模型的框反而准。"""
    lines = [ln for ln in (text or "").split(chr(10)) if norm(ln)]
    if not lines:
        return False
    n = max(len(norm(ln)) for ln in lines)
    w, h = box[2] - box[0], box[3] - box[1]
    if vertical:
        return w / len(lines) < 0.5 * (h / n) / aspect
    return h / len(lines) < 0.5 * (w / n) * aspect


def _differs(model, local):
    """模型读的和本地读的差很多（本地认出的字够多、又不在模型的结果里）。"""
    a, b = norm(model), norm(local)
    return len(b) >= 3 and b not in a and sim(model, local) < 50


def _fold(text):
    """比字用：去掉空格、中点，全角半角统一（「制作·著作」和「制作・著作」算一样）。"""
    return re.sub(r"[\s·・･]", "", unicodedata.normalize("NFKC", norm(text)))


def _doubt(model, local, score, kind=None):
    """本地读得很有把握，模型整帧读的却不一样，截特写再问（两种读法都给它，让它对着特写定）：
    - 置信度 0.95 以上，模型读的和它整体差很多：多半是模型看整帧时编的（竖排海报「西和賀の良さを 全国に発信しよう」
      读成「冬の食と手に発信しよう」）。只是结尾几个字一样，_differs 按片段比觉得像，不会再问；这里看本地读的字有多少在
      模型读的里面。本地只认出一部分的（字在模型读的里面）不算。
    - 字幕（caption），置信度 0.98 以上，模型只改了一两个字：模型常把清清楚楚的字改错（「鮭とば」→「鮭とは」、
      「差間正樹さん」→「蓬間 正樹さん」、「クチコ」→「ナマコ」），也有本地真读错的（「カ一ブ」→「カーブ」），对着特写定。"""
    a, b = norm(model), norm(local)
    if score >= 0.95 and len(b) >= 3 and b not in a and covered(local, model) < 0.6:
        return True
    fa, fb = _fold(model), _fold(local)
    return kind == "caption" and score >= 0.98 and len(fb) >= 2 and fa != fb and abs(len(fa) - len(fb)) <= 2


TRUST_LOCAL = 0.9  # 本地 OCR 置信度到这么高，模型改字得有特写读法作证


def _same(a, b, th=90):
    """两种读法算一样：去掉空格、中点后全同，或者整句很像（th）。"""
    fa, fb = _fold(a), _fold(b)
    return bool(fa) and (fa == fb or full_sim(fa, fb) >= th)


# 本地 OCR 常认混的形近字（汉字、片假名、长音、破折号）：本地有把握的行里只差这些字时，用模型读的
_LOOKALIKE = [set("一ー－―‐-"), set("又ヌ"), set("口ロ"), set("力カ"), set("工エ"), set("夕タ"), set("二ニ"), set("八ハ"),
              set("卜ト"), set("〇○Oo0"), set("へヘ"), set("べベ"), set("ぺペ"), set("り リ"), set("七セ"), set("干千于")]


def _raw(text):
    """比形近字用：只去掉空格、中点，统一全角半角（_fold 会把片假名转成平假名、去掉长音，比不出「一」「ー」）。"""
    return re.sub(r"[\s·・･]", "", unicodedata.normalize("NFKC", text))


def _lookalike(a, b):
    """a、b 只差本地常认混的形近字（「カ一ブ」「カーブ」、「アイ又」「アイヌ」）。"""
    return a != b and len(a) == len(b) and all(x == y or any(x in g and y in g for g in _LOOKALIKE) for x, y in zip(a, b))


def _keep_local(first, close, local):
    """本地读得很有把握的字幕：本地读出的字一律保留，模型只能补本地没读到的——整行（「こんなんありますよ」）、
    行头行尾（「これ以上のことはない」→「…ないべ」），或者改本地常认混的形近字（「カ一ブ」→「カーブ」）。
    模型改本地读出来的字（「鮭とば」→「鮭とは」、「作りを守る」→「作り続ける」、「くれた思いました」→「くれたと思いました」、
    「知らしめたい」→「知らせたい」）、删本地读出来的字（「ひとり 独身」→「ひとり」）都不算：同一个模型整帧、特写读两次，
    常常两次都把少见的说法读成常见的，两次一致也不是证据。模型补的字要特写（close）里也有才用。"""
    seen = _fold(close or "")
    ok = lambda m: bool(seen) and _fold(m) in seen
    lines = [ln for ln in local.split("\n") if ln.strip()]
    folded = [_fold(ln) for ln in lines]
    out, used, at = [], set(), -0.5
    for m in [ln for ln in first.split("\n") if ln.strip()]:
        fm, j, how = _fold(m), None, None
        for k, fl in enumerate(folded):
            if k in used or not fl:
                continue
            if fl in fm:
                j, how = k, "extend"
            elif _lookalike(_raw(m), _raw(lines[k])):
                j, how = k, "lookalike"
            elif fm in fl or full_sim(fm, fl) >= 50:
                j, how = k, "local"
            if j is not None:
                break
        if j is None:  # 本地没读到的一整行
            if ok(m):
                out.append((at + 0.1, m))
                at += 0.1
            continue
        used.add(j)
        at = j
        out.append((j, m if how != "local" and ok(m) else lines[j]))
    # 零交集不变量：高置信度本地字幕与模型读出的内容没有任何一行对得上时（典型为换句过渡帧/错配），
    # 严禁把两句毫不相干的话硬拼在一起，直接保留本地结果。
    if not used and sum(len(fl) for fl in folded) >= 3:
        return "\n".join(lines)
    out += [(k, ln) for k, ln in enumerate(lines) if k not in used]  # 模型没读到的本地行照留
    return "\n".join(t for _, t in sorted(out, key=lambda x: x[0]))


def _is_subseq(sub: str, full: str) -> bool:
    """sub 的全部字符是否按原顺序完整出现在 full 中。"""
    if not sub:
        return False
    it = iter(full)
    return all(ch in it for ch in sub)


def _settle(first, close, local, score, moving=False, lock_local=False):
    """字幕上模型整帧读的（first）和本地读的（local）不一样时，按特写再读的（close）定用哪个。返回 (字, 有没有证据)。
    - 滚动的字（片尾字幕）：本地读的是跟着字走、各帧拼出来的，特写和整帧逐字一样用模型的，否则用本地的。
    - lock_local=True（弱视觉模型保守模式）且本地有把握（>=0.9）：本地读出的字照留，模型只能补行首行尾或改形近字（_keep_local）。
    - lock_local=False（默认，配合 1920p 整帧 + 4K 特写 + 逐字禁脑补提示词）：直接采用模型特写确认的结果；
      若特写为空（未读出）且本地高置信，则回退保留本地文字；三方完全对不上时标为 unverified。"""
    if score >= TRUST_LOCAL and moving:
        if close and (_fold(close) == _fold(first) or _same(close, local, 100)):
            return close, True
        return local, True
    if lock_local and score >= TRUST_LOCAL:
        return _keep_local(first, close, local), True
    if not close and score >= TRUST_LOCAL:
        return local, True
    if close and (_same(close, first) or _same(close, local) or (score >= TRUST_LOCAL and _is_subseq(_fold(local), _fold(close)))):
        return close, True
    return (close or first), False


def _inline_text(s: str) -> str:
    return (s or "").strip().replace("\n", " / ")


def _caption_ocr_check(text, first, close, local, kind, *, sure=True, unseen=False):
    """仅对整帧已确认为 kind='caption'（后期叠加字幕/标题，天然排除 scene 实物字与瓦片/背景杂讯）的条目，
    纯粹在大模型自身视觉复核出现不确定性（整帧与特写两次读法不一致，或明确有字但特写模糊未看清返回空串）时生成人工核对标记；
    绝不依赖本地 RapidOCR 的假高分置信度（避免本地错字触发误报）。"""
    if kind != "caption":
        return None
    ft, fl, ff, fc = _fold(text or ""), _fold(local or ""), _fold(first or ""), _fold(close or "")
    if unseen:
        # 整帧漏检但带红框整帧已确认为画面字幕（caption），特写因字迹模糊/艺术字未敢盲猜返回空串：提示人工核对
        if not fc and fl:
            return {"alt": "", "reason": "整帧确认为画面字幕但特写字迹模糊未能看清，请对照画面核对"}
        return None
    if not sure:
        # 必须整帧与特写两次视觉复核均实际读出文字（排除本地仅 'ER' 乱码且特写为空的单次背景纹理幻觉）
        if not (ff and fc):
            return None
        alt = first if ff != ft else (close if fc != ft else "")
        reason = (
            f"整帧读为「{_inline_text(first)}」、特写读为「{_inline_text(close)}」，两次复核字迹有出入，请对照画面确认"
            if ff != fc else "整帧与特写复核字迹有出入，请对照画面确认"
        )
        return {"alt": alt, "reason": reason}
    # 整帧已读出 caption，且该处确有中日韩笔画（非纯英文噪点），但特写因字迹模糊按“禁乱猜”返回了空串
    if not fc and ff and bool(_CJK.search(local or "")):
        alt = first if ff != ft else ""
        reason = (
            f"特写字迹模糊未看清（整帧读为「{_inline_text(first)}」），请对照画面确认"
            if alt else "明确为画面字幕但特写字迹模糊未能完全确认，请对照画面核对"
        )
        return {"alt": alt, "reason": reason}
    return None


class _Frame:
    """一个画面时刻：从原视频按原分辨率截的整帧，缩小给模型看，按需截特写。"""

    def __init__(self, path, out_dir, width, mask=()):
        """mask：排除区（台标、角标）。特写里把排除区涂黑，免得截大框的特写时把台标也截进去、模型读成这块的字。"""
        from ..sources.ocr import _imread

        self.img = _imread(str(path)) if path else None
        self.path, self.dir, self.width = path, out_dir, width
        self.mask = [g["rect"] for g in mask or () if g.get("exclude")]

    def scaled(self, name):
        import cv2

        from ..sources.ocr import _imwrite

        H, W = self.img.shape[:2]
        img = self.img if W <= self.width else cv2.resize(self.img, (self.width, round(H * self.width / W)),
                                                          interpolation=cv2.INTER_AREA)
        p = os.path.join(self.dir, f"{name}.jpg")
        return p if _imwrite(p, img) else None

    def marked(self, r, name, hide=()):
        """带红框标注目标文字位置的整帧画面（供整帧漏检项结合全屏版面构图判断 kind，红框外扩不压笔画）。
        hide：同帧别处已被整帧识别出的文字框列表；将不与目标框 r 重叠的其他文字区域涂暗遮住，
        既完整保留墙面、相框、卡片等全屏载体构图，又物理阻断模型在特写模糊时偷瞄串读底部亮白字幕。"""
        import cv2

        from ..sources.ocr import _imwrite

        H, W = self.img.shape[:2]
        img = self.img.copy() if W <= self.width else cv2.resize(
            self.img, (self.width, round(H * self.width / W)), interpolation=cv2.INTER_AREA
        )
        mh, mw = img.shape[:2]
        pad = max(3, round(mw * 0.003))
        thick = max(2, round(mw * 0.002))
        x0, y0 = max(0, int(r[0] * mw) - pad), max(0, int(r[1] * mh) - pad)
        x1, y1 = min(mw - 1, int(r[2] * mw) + pad), min(mh - 1, int(r[3] * mh) + pad)
        if hide and x1 > x0 and y1 > y0:
            keep_patch = img[y0:y1 + 1, x0:x1 + 1].copy()
            for hb in hide:
                if not hb or overlap(r, hb) >= 0.05:
                    continue
                hx0, hy0 = max(0, int(hb[0] * mw)), max(0, int(hb[1] * mh))
                hx1, hy1 = min(mw, int(round(hb[2] * mw))), min(mh, int(round(hb[3] * mh)))
                if hx1 > hx0 and hy1 > hy0:
                    img[hy0:hy1, hx0:hx1] = 36
            img[y0:y1 + 1, x0:x1 + 1] = keep_patch
        cv2.rectangle(img, (x0, y0), (x1, y1), (48, 59, 255), thick)
        p = os.path.join(self.dir, f"{name}_ctx.jpg")
        return p if _imwrite(p, img) else None

    def crop(self, r, name):
        """这一块字的特写：原分辨率，四周多留一圈（左右留字宽的 15%，上下留字高的 30%），太宽的缩到 CROP_MAX_W。"""
        import cv2

        from ..sources.ocr import _imwrite

        H, W = self.img.shape[:2]
        mx, my = (r[2] - r[0]) * 0.15 + 0.01, (r[3] - r[1]) * 0.3 + 0.01
        X0, Y0 = max(0, int((r[0] - mx) * W)), max(0, int((r[1] - my) * H))
        X1, Y1 = min(W, int((r[2] + mx) * W)), min(H, int((r[3] + my) * H))
        if X1 - X0 < 4 or Y1 - Y0 < 4:
            return None
        c = self.img[Y0:Y1, X0:X1]
        m = 0.0  # 涂的是画面本身：排除区画的就是台标的范围，不用外扩（外扩一圈会涂掉旁边招牌、书脊上的字，读错）
        for g in self.mask:
            gx0, gy0 = max(X0, int((g[0] - m) * W)), max(Y0, int((g[1] - m) * H))
            gx1, gy1 = min(X1, int((g[2] + m) * W)), min(Y1, int((g[3] + m) * H))
            if gx1 > gx0 and gy1 > gy0:
                c = c.copy() if c.base is not None else c
                c[gy0 - Y0:gy1 - Y0, gx0 - X0:gx1 - X0] = 0
        if c.shape[1] > CROP_MAX_W:
            c = cv2.resize(c, (CROP_MAX_W, round(c.shape[0] * CROP_MAX_W / c.shape[1])), interpolation=cv2.INTER_AREA)
        p = os.path.join(self.dir, f"{name}.jpg")
        return p if _imwrite(p, c) else None


def _recheck_path(llm, p, cands, errors=None, ctx_path=None):
    """给定已裁好的特写图路径（单张或按时间排好的前后两张列表），问视觉模型：
    - ctx_path 为 None（整帧已定好 kind）：仅看高清特写核对笔画并返回 {"text"}；
    - ctx_path 不为 None（整帧未检出该框）：同时附上带红框的整帧画面与高清特写，由整帧判断 kind、特写转写 text。"""
    crop_paths = [x for x in (p if isinstance(p, (list, tuple)) else [p]) if x]
    if not crop_paths:
        return {}
    cand = "\n".join(f"候选 {i + 1}：{c.replace(chr(10), ' / ')}" for i, c in enumerate(dict.fromkeys(c for c in cands if c)))
    from .client import FatalLLMError

    try:
        if ctx_path:
            if len(crop_paths) >= 2:
                crops_im = [
                    {"path": crop_paths[0], "label": "红框处的放大特写（前段时刻）", "detail": "high"},
                    {"path": crop_paths[1], "label": "红框处的放大特写（后段时刻）", "detail": "high"},
                ]
            else:
                crops_im = [{"path": crop_paths[0], "label": "红框处的放大特写", "detail": "high"}]
            g = llm.chat_json(
                UNSEEN_RECHECK_SYSTEM, cand or "（没有候选）",
                images=[{"path": ctx_path, "label": "整帧画面（红框标出目标位置）", "detail": "high"}, *crops_im],
            )
        else:
            if len(crop_paths) >= 2:
                crops_im = [
                    {"path": crop_paths[0], "label": "特写（前段时刻）", "detail": "high"},
                    {"path": crop_paths[1], "label": "特写（后段时刻）", "detail": "high"},
                ]
            else:
                crops_im = [{"path": crop_paths[0], "label": "特写", "detail": "high"}]
            g = llm.chat_json(RECHECK_SYSTEM, cand or "（没有候选）", images=crops_im)
    except (Cancelled, FatalLLMError):
        raise
    except Exception as ex:
        log(f"  特写再问失败：{ex}")
        if errors is not None:
            errors.append(ex)
        return {}
    out = {"text": (g.get("text") or "").strip().replace(" / ", "\n")}
    if ctx_path and g.get("kind") in ("caption", "scene"):
        out["kind"] = g["kind"]
    return out


def _recheck(llm, frame, r, cands, name, with_context=False):
    """截特写再问一次（with_context=True 时一并附上带红框的整帧供判断 kind）。"""
    p = frame.crop(r, name) if frame.img is not None else None
    ctx = frame.marked(r, name) if (with_context and p and frame.img is not None) else None
    return _recheck_path(llm, p, cands, ctx_path=ctx)


def _merge_into(keep, others):
    """被切开的几块合成一条：时间与几何框均取并集，维持事件对象不变量（每块字的框和文字都留着）。"""
    from ..sources.ocr import _zone

    all_evs = [keep, *others]
    keep["start"] = round(min(e["start"] for e in all_evs), 3)
    keep["end"] = round(max(e["end"] for e in all_evs), 3)
    keep["pieces"] = [p for e in all_evs for p in (e.get("pieces") or [[*e["rect"], e["text"]]])]
    keep["merged"] = [*keep.get("merged", []), *[e["id"] for e in others]]
    if all("text_local" in e for e in all_evs):
        loc_lines = []
        for e in all_evs:
            for ln in (e.get("text_local") or "").split("\n"):
                if ln and ln not in loc_lines and not any(ln in prev for prev in loc_lines):
                    loc_lines.append(ln)
        keep["text_local"] = "\n".join(loc_lines)
    # 无论是否标记 moving，合并多行/多列时都必须同步更新几何框为并集，防止文字合并成两行而框只留在第一行
    rect = [round(v, 4) for v in _union([e["rect"] for e in all_evs])]
    crop_rect = [round(v, 4) for v in _union([e.get("crop_rect") or e["rect"] for e in all_evs])]
    keep["rect"] = rect
    keep["crop_rect"] = crop_rect
    keep["snap_rect"] = list(rect)
    keep["zone"] = _zone(rect, keep.get("vertical"))


def _strip_earlier_lines(big, small):
    """逐行先后渐显的画面字（small 比 big 早出现 >= 0.4s，big 是多行字幕，且 small 恰好对应 big 里的整行）：
    不再把 small 并进 big 拉早起点，而是把 small 那几行从 big 里剥离，让先出和后出的行各自保留真实出现时间与几何框。
    注：若 big 在复核时因 VLM 框囊括了 small 被 track_region 往回拉早了 start，需按 start_local 判断并在剥离后恢复。
    返回 True 表示已剥离（跳过常规合并）。"""
    from ..sources.ocr import _zone

    big_start = big.get("start_local", big["start"])
    if (big_start - small["start"] < 0.4
            or big.get("kind") == "scene" or small.get("kind") == "scene"
            or small.get("dropped")):
        return False
    big_lines = [l for l in (big.get("text") or "").split("\n") if l.strip()]
    small_norms = {norm(l) for l in (small.get("text") or "").split("\n") if norm(l)}
    if len(big_lines) < 2 or not small_norms:
        return False
    rem_lines = [l for l in big_lines if norm(l) not in small_norms]
    if not rem_lines or len(rem_lines) == len(big_lines):
        return False
    big["text"] = "\n".join(rem_lines)
    big["lines"] = len(rem_lines)
    if big_start > big["start"]:
        big["start"] = round(big_start, 3)
    pieces = big.get("pieces") or []
    rem_pieces = [p for p in pieces if norm(p[4]) not in small_norms]
    if rem_pieces:
        big["pieces"] = rem_pieces
        rect = [round(v, 4) for v in _union([p[:4] for p in rem_pieces])]
        big["rect"] = rect
        big["crop_rect"] = list(rect)
        big["snap_rect"] = list(rect)
        big["zone"] = _zone(rect, big.get("vertical"))
    return True


def _same_multiline_block(big, small):
    """small 是否精确对应多行字幕 big 的某一整行且空间紧邻对齐（用于跨帧复核后 VLM 框略偏但实为同一多行块的去重/剥离）。"""
    big_lines = [norm(l) for l in (big.get("text") or "").split("\n") if norm(l)]
    st = norm(small.get("text") or "")
    if len(big_lines) < 2 or not st or st not in big_lines:
        return False
    if bool(big.get("vertical")) != bool(small.get("vertical")):
        return False
    ra, rb = big["rect"], small["rect"]
    if not big.get("vertical"):
        line_h = max((ra[3] - ra[1]) / len(big_lines), rb[3] - rb[1], 0.02)
        ov_x = min(ra[2], rb[2]) - max(ra[0], rb[0])
        min_w = min(ra[2] - ra[0], rb[2] - rb[0])
        vgap = max(ra[1], rb[1]) - min(ra[3], rb[3])
        return min_w > 0 and ov_x >= 0.5 * min_w and vgap <= 0.5 * line_h
    line_w = max((ra[2] - ra[0]) / len(big_lines), rb[2] - rb[0], 0.015)
    ov_y = min(ra[3], rb[3]) - max(ra[1], rb[1])
    min_h = min(ra[3] - ra[1], rb[3] - rb[1])
    hgap = max(ra[0], rb[0]) - min(ra[2], rb[2])
    return min_h > 0 and ov_y >= 0.5 * min_h and hgap <= 0.5 * line_w


def _trim_cross_card_dup(big, small):
    """small 只是 big 的局部真子串（如同行公共角标 'BS4K' vs '日 BS4K'、'水' vs '水 BS4K 夜8:00'），
    且 small 比 big 早出现或晚消失 >= 1.0s（即前后两张卡片 abcdefg 与 hijkefg 共享了公共部分 efg）：
    严禁把 small 的跨段时间并进 big 拉偏 big 起止时间；将 small 裁剪到与 big 不重叠的时段保留给相邻卡片。"""
    if (norm(small.get("text") or "") == norm(big.get("text") or "")
            or big.get("kind") == "scene" or small.get("kind") == "scene"
            or small.get("dropped")):
        return False
    big_start = big.get("start_local", big["start"])
    big_end = big["end"]
    early = big_start - small["start"]
    late = small["end"] - big_end
    if early < 1.0 and late < 1.0:
        return False
    if big_start > big["start"]:
        big["start"] = round(big_start, 3)
    if early >= 1.0 and late < 1.0:
        small["end"] = round(big_start, 3)
    elif late >= 1.0 and early < 1.0:
        small["start"] = round(big_end, 3)
    return True


def fold_dups(events):
    """复核完同一块字还剩几条的，并成一条：本地切出的一小块在另一个画面时刻单独复核，模型读出整块、按整块重新找了时间，
    就和本地认全的那条重复了；或者模型那一刻只读出标题的一个字。条件：框大半落在另一条里（或精确命中多行字幕的某一整行且紧邻对齐）、
    时间大半重叠、字是它的一部分。
    若 small 比 big 早出现 >= 0.4s 且恰好是 big 多行字幕里的整行（逐行渐显），则从 big 剥离该行而非吞并；
    若 small 是同行局部公共词且早出现/晚消失 >= 1.0s（跨卡片共享角标），则保持 big 时间并将 small 裁回非重叠段。
    返回被并掉的条数。"""
    keep, gone = sorted(events, key=lambda e: -_area(e["rect"])), set()
    for i, big in enumerate(keep):
        if big["id"] in gone:
            continue
        for small in keep[i + 1:]:
            inter = min(big["end"], small["end"]) - max(big["start"], small["start"])
            small_bg_moving = (
                bool(small.get("moving")) and not small.get("scroll")
                and not big.get("moving") and big.get("kind") == "caption"
                and _area(small["rect"]) <= 0.6 * _area(big["rect"])
            )
            if (small["id"] in gone or big.get("moving") or (small.get("moving") and not small_bg_moving) or not norm(small["text"])
                    or (big.get("dropped") and not small.get("dropped"))  # 不把有用的并进杂讯里
                    or (big.get("unverified") and not small.get("unverified"))  # 不把已确认的并进未确认里
                    or inter < 0.5 * min(big["end"] - big["start"], small["end"] - small["start"])
                    or norm(small["text"]) not in norm(big["text"])):
                continue
            if _covered(big["rect"], small["rect"]) < 0.8 and not _same_multiline_block(big, small):
                continue
            if _strip_earlier_lines(big, small):
                log(f"  {big['id']}：与早出现的 {small['id']}（{small['text'].replace(chr(10), ' / ')}）为逐行渐显，保留各自出现时间")
                continue
            if _trim_cross_card_dup(big, small):
                log(f"  {big['id']}：与跨时段公共块 {small['id']}（{small['text'].replace(chr(10), ' / ')}）不合并时间，各自保留在屏时段")
                continue
            _merge_into(big, [small])
            if big.get("ocr_check") and not small.get("ocr_check") and _same(big.get("text") or "", small.get("text") or ""):
                big.pop("ocr_check", None)
            gone.add(small["id"])
            log(f"  {big['id']}：{small['id']}（{small['text'].replace(chr(10), ' / ')}）是同一块字，合成一条")
    events[:] = [e for e in events if e["id"] not in gone]
    for e in events:
        e.pop("start_local", None)
    return len(gone)


def refine_ocr(events, cfg, workdir, cache_dir, video=None, size=None, batch=4, unread=None):
    """size：原视频的 (宽, 高)，特写按这个分辨率截。没有原视频时退回只看识别时截的特写（一批 batch 张）。
    unread：本地找到位置但认不出字的地方（sources/ocr.scan），有原视频时也去看。"""
    from .client import LLM, FatalLLMError

    llm = LLM(cfg, vision=True, cache_dir=cache_dir, effort=cfg.effort("vision"))
    workers = refine_workers(cfg, llm)
    frames = bool(video and os.path.exists(str(video)) and size)
    # 按画面复核时从原视频重新截画面，用不着识别时存的截图：没存下截图的（跟踪时拆开 / 合并的轨迹偶尔会丢）也要看，
    # 否则它们整个跳过复核，乱码直接进字幕（「加熱用のわに」读成「加他用のbに」，整理时还被编成了一句台词）
    todo = [e for e in events if (frames or e.get("crop")) and "text_local" not in e]
    # 台标、振假名不用复核。按画面复核时，判成杂讯的（很短、一闪而过）也看：本地常常只认出花字标题的一小块
    # （「森のなかのふたり」只认出「たり」、只闪了半秒），模型看整帧能读出整个标题；看不出字的照旧当杂讯，不再追问
    todo = [e for e in todo if not e.get("prefiltered") or (frames and e.get("dropped") == "junk")]
    unread = (unread or []) if frames else []
    log(f"视觉大模型复核画面字：{len(todo)} 条" + (f"，另看本地认不出字的 {len(unread)} 处" if unread else ""))
    if not todo and not unread:
        return events
    try:
        if frames:
            return _refine_frames(llm, events, todo, cfg, workdir, video, size, unread, workers=workers)
        return _refine_crops(llm, events, todo, workdir, batch, workers=workers)
    except FatalLLMError as ex:
        err = FatalLLMError(
            f"视觉大模型复核失败，已中止流程（不回退本地 OCR；已成功复核的画面均已保存在 llm_cache，"
            f"修复接口或更换 [llm] vision_model 后重跑即可续跑）：{ex}"
        )
        err.status = getattr(ex, "status", None)
        raise err from ex
    finally:
        for d in ("frames", "read"):
            shutil.rmtree(os.path.join(workdir, "crops", d), ignore_errors=True)


def plan_unread(moments, unread):
    """本地认不出字的地方：它停留的时间里已经有要复核的画面时刻（那一帧整个都会读），就不另看；
    否则在它框得最全的那一刻加一个画面时刻。返回 {新加的时刻: [那块地方的框]}。"""
    hints = {}
    for u in sorted(unread, key=lambda u: u["t"]):
        if any(u["start"] - 0.01 <= m <= u["end"] + 0.01 for m in list(moments) + list(hints)):
            continue
        hints[u["t"]] = [u["rect"]]
    for t in hints:
        moments[t] = []
    return hints


def merge_2col_vertical_slices(events, aspect=16 / 9):
    """识别并重组被横排 OCR 逐行横切的双列紧邻竖排小字（如「作作 / 曲詞 / 町北 / 田原」）：
    条件：>=3 个横排短片（每片 1~2 字、宽 < 0.08）、左右边界紧密对齐（|dx| < 0.02）、
    纵向紧密堆叠（相邻间距 <= 0.35 倍片高）、时间重叠 > 0.5s，且整体外接框呈竖排（高 > 宽*aspect*1.5）。
    合并为 1 个 vertical=True 候选框供 VLM 整块重读，避免碎成七八块乱码。返回合并掉的条数。"""
    from ..sources.ocr import _zone

    cands = [e for e in events if not e.get("vertical") and not e.get("moving")
             and 1 <= len(norm(e.get("text") or "")) <= 2 and (e["rect"][2] - e["rect"][0]) < 0.08]
    if len(cands) < 3:
        return 0
    gone = set()
    for i, a in enumerate(cands):
        if a["id"] in gone:
            continue
        grp = [a]
        for b in cands[i + 1:]:
            if b["id"] in gone:
                continue
            if min(a["end"], b["end"]) - max(a["start"], b["start"]) <= 0.5:
                continue
            if abs(a["rect"][0] - b["rect"][0]) < 0.02 and abs(a["rect"][2] - b["rect"][2]) < 0.02:
                grp.append(b)
        if len(grp) < 3:
            continue
        grp.sort(key=lambda e: e["rect"][1])
        # 检查纵向紧密连续（允许轻微重叠，最大间隙 <= 0.35 倍片高）
        tight = [grp[0]]
        for x in grp[1:]:
            prev = tight[-1]["rect"]
            ph = max(prev[3] - prev[1], x["rect"][3] - x["rect"][1], 0.015)
            if x["rect"][1] - prev[3] <= 0.35 * ph:
                tight.append(x)
        if len(tight) < 3:
            continue
        u = _union([x["rect"] for x in tight])
        if (u[3] - u[1]) <= (u[2] - u[0]) * aspect * 1.5:
            continue
        keep = tight[0]
        keep["vertical"] = True
        _merge_into(keep, tight[1:])
        keep["text"] = "\n".join(x["text"] for x in tight)
        keep["lines"] = len(tight)
        keep["score"] = min(keep.get("score", 0.5), 0.7)  # 触发 VLM 整块重读
        keep["zone"] = _zone(keep["rect"], True)
        gone.update(x["id"] for x in tight[1:])
    if gone:
        events[:] = [e for e in events if e["id"] not in gone]
    return len(gone)


def _refine_frames(llm, events, todo, cfg, workdir, video, size, unread=(), workers=1):
    from .client import FatalLLMError

    W, H = size
    aspect = W / max(1, H)
    n_2col = merge_2col_vertical_slices(events, aspect)
    if n_2col:
        id_set = {e["id"] for e in events}
        todo = [e for e in todo if e["id"] in id_set]
        log(f"  重组被横切的双列竖排碎片：{n_2col} 块")
    width = cfg.ocr.refine_frame_width if cfg.ocr.refine_frame_width >= 1024 else 1920
    vlm_box = bool(getattr(cfg.ocr, "refine_vlm_box", True))
    scroll_mode = getattr(cfg.ocr, "refine_scroll", "single")
    lock_local = bool(getattr(cfg.ocr, "refine_lock_local", False))
    skip_small_scene = bool(getattr(cfg.ocr, "refine_skip_small_scene", False))
    regions = [g.model_dump() for g in cfg.ocr.regions]
    frame_dir = os.path.join(workdir, "crops", "frames")
    read_dir = os.path.join(workdir, "crops", "read")
    os.makedirs(read_dir, exist_ok=True)
    scroll_gone, scroll_added = set(), []
    if scroll_mode in ("filmstrip", "slit"):
        from .refine_scroll import refine_scrolling_clusters

        scroll_gone, scroll_added = refine_scrolling_clusters(llm, events, todo, cfg, workdir, video, size, read_dir)
        if scroll_gone:
            todo = [e for e in todo if e["id"] not in scroll_gone]
    moments = plan_moments(todo)
    hints = plan_unread(moments, unread)
    times = sorted(moments)
    log(f"  按画面复核：{len(times)} 个画面时刻" + (f"（其中 {len(hints)} 个是专门看本地认不出字的地方）" if hints else "")
        + f"，整帧画面 {min(W, width)} 宽，特写按原视频 {W}x{H} 截"
        + ("，优先采用模型分块与框" if vlm_box else "")
        + (f"，滚动字幕：{scroll_mode}" if scroll_mode != "single" else "")
        + ("，锁定高分本地识别" if lock_local else "")
        + ("，跳过小字实物特写" if skip_small_scene else "")
        + (f"，并发 {workers}" if workers > 1 else ""))
    gone, added, split_added, short = set(scroll_gone), [], list(scroll_added), []
    n = {"read": 0, "matched": 0, "merged": 0, "split": 0, "missed": 0, "recheck": 0, "unseen": 0, "retimed": 0,
         "kept_local": 0, "unconfirmed": 0, "frames_ok": 0, "api_err": 0, "recheck_err": 0, "last_err": ""}
    chunk = 12  # 原分辨率的整帧一张几 MB：一次截一小批，用完就删
    _frames_loop(llm, events, moments, times, chunk, video, W, H, aspect, width, regions, frame_dir, read_dir,
                 gone, added, short, n, workdir, hints, workers=workers, skip_small_scene=skip_small_scene,
                 unread=unread, lock_local=lock_local, vlm_box=vlm_box, split_added=split_added)
    if n["api_err"] > 0 or n["recheck_err"] > 0:
        raise RuntimeError(
            f"视觉复核有 {n['api_err']} 帧、{n['recheck_err']} 次特写因接口报错未能完成"
            f"（已成功 {n['frames_ok']} 帧均已缓存），已暂停后续流程以保护识别与翻译效果；"
            f"待接口恢复后重试即可只补跑失败项并继续：{n['last_err']}"
        )
    progress(len(times), len(times), "复核")
    n["missed"] = len(added)
    log(f"  模型读到 {n['read']} 块字：对上本地 {n['matched']} 条（其中 {n['retimed']} 条本地只认出一小块、重新找了时间），"
        f"合并本地切开的 {n['merged']} 块"
        + (f"，拆开本地粘连的 {n['split']} 块" if n["split"] else "")
        + f"，补出本地漏掉的 {n['missed']} 处；模型没读到的 {n['unseen']} 条；截特写再问 {n['recheck']} 次"
        + (f"；模型改的字特写没作证、保留本地读法 {n['kept_local']} 条" if n["kept_local"] else "")
        + (f"；整帧读到、特写没读出同样字的 {n['unconfirmed']} 处不补" if n["unconfirmed"] else ""))
    if short:
        _retry_short(llm, short, workdir, video, 4, float(cfg.ocr.fps), workers=workers)
    events[:] = sorted([e for e in events if e["id"] not in gone] + split_added + added, key=lambda e: (e["start"], e["rect"][1]))
    fold_dups(events)
    return events


def _needs_small_recheck(box, text, vertical, kind, aspect, skip_small_scene):
    """字高不足 SMALL_LINE 时需要截特写再问；开启跳过小字实物时，已判为 scene 的不额外重问。"""
    if skip_small_scene and kind == "scene":
        return False
    return _line_px(box, text, vertical, aspect) < SMALL_LINE


def _match_sub_local(it, its, all_pieces):
    """按空间归属与文本相似度找出粘连本地框中对应当前 VLM 分块 it 的本地子文本；本地未识出该块时返回空串。"""
    hit_texts = []
    for p in all_pieces:
        pt = (p[4] if len(p) > 4 else "") or ""
        if not norm(pt):
            continue
        if full_sim(it["text"], pt) >= 70 or (len(norm(it["text"])) >= 2 and sim(it["text"], pt) >= 80 and len(norm(pt)) <= len(norm(it["text"])) + 2):
            hit_texts.append(pt)
        elif len(all_pieces) > 1:
            best_it = max(its, key=lambda x: _inter(x["box"], p[:4]))
            if best_it is it and sim(it["text"], pt) >= 50:
                hit_texts.append(pt)
    return "\n".join(hit_texts)


def _plan_frame_groups(frame, key, groups, gone, aspect, n, recheck_jobs, frame_tag, skip_small_scene=False,
                       frame_ok=True, visible=(), boxes=None, t=None, all_events=(), vlm_box=False):
    """规划一帧内所有组：就地完成合并与计数字段，将需要截特写再问的条目加入本批共享的 recheck_jobs。"""
    from ..sources.ocr import compose_text

    entries = []
    for ei, (evs, its) in enumerate(groups):
        keep = evs[0]
        local, n_lines, _ = compose_text(evs, vertical=bool(keep.get("vertical")))
        if frame_ok or its:
            keep["text_local"] = local
        if len(evs) > 1:
            _merge_into(keep, evs[1:])
            if keep.get("moving") and not any(e.get("scroll") for e in evs) and any(not e.get("moving") for e in evs):
                keep.pop("moving", None)
            keep["text"] = local
            keep["lines"] = n_lines
            gone.update(e["id"] for e in evs[1:])
            n["merged"] += len(evs) - 1
            log(f"  {keep['id']}：和 {'、'.join(e['id'] for e in evs[1:])} 是同一块字（本地切开了），合成一条")
        if not its and keep.get("dropped") == "junk":
            continue  # 判成杂讯的、模型也没读到：照旧当杂讯
        if not its:  # 模型没读到这处字：截特写再问；还是读不出就保持本地结果
            n["unseen"] += 1
            entries.append((ei, "unseen", evs, keep, local, None, None, None, 0.0))
            continue
        n["matched"] += 1
        # 同一个本地框同时命中了叠加字幕与实物背景字时，只保留叠加字幕，避免背景字撑大框或带偏类型
        caps = [it for it in its if it.get("kind") == "caption"]
        if caps and len(caps) < len(its):
            its = caps
        its = _reading_order(its, keep.get("vertical"))
        score = max(e.get("score", 0) for e in evs)
        ev_boxes = [boxes[e["id"]] for e in evs if boxes and e["id"] in boxes]
        ev_ids = {e["id"] for e in evs}
        # 开启模型分框且为非移动静态字幕时：若本地单框粘连了模型明确拆开的多块独立文字（如播出时间 + 艺术字标题），按模型分块拆成独立条目
        if vlm_box and len(its) >= 2 and not any(e.get("moving") or _moved(e) for e in evs):
            base_rect = _union(ev_boxes or [keep["rect"]])
            all_pieces = list(keep.get("pieces") or [[*keep["rect"], local]])
            # 原本地文字已认出的那一块优先继承原条目 ID（如 o17 保留『夜7:30』，新拆出的『ぶらり』分配为 o17_2）
            paired = [(it, _match_sub_local(it, its, all_pieces)) for it in its]
            paired.sort(key=lambda pair: (0 if pair[1] else 1))
            n["split"] = n.get("split", 0) + len(its) - 1
            for si, (it, sub_local) in enumerate(paired):
                if si == 0:
                    sub_ev, is_extra = keep, False
                else:
                    sub_ev = dict(keep, id=f"{keep['id']}_{si + 1}")
                    sub_ev.pop("merged", None)
                    is_extra = True
                sub_box = it["box"]
                sub_text = it["text"]
                sub_kind = it["kind"] if it.get("kind") in ("caption", "scene") else "caption"
                sub_vert = (sub_box[3] - sub_box[1]) > 1.5 * (sub_box[2] - sub_box[0]) * aspect and len(norm(sub_text)) > 1
                sub_ev["vertical"] = sub_vert
                sub_ev["text_local"] = sub_local
                if not sub_local:
                    need_check = (sub_kind == "caption") or _needs_small_recheck(
                        sub_box, sub_text, sub_vert, sub_kind, aspect, skip_small_scene
                    )
                    mode = "recheck" if need_check else "none"
                else:
                    need_settle = _fold(sub_text) != _fold(sub_local) and (
                        score >= TRUST_LOCAL or (sub_kind == "caption" and full_sim(sub_text, sub_local) < 90)
                    )
                    need_check = (
                        need_settle or _differs(sub_text, sub_local) or _doubt(sub_text, sub_local, score, sub_kind)
                        or _needs_small_recheck(sub_box, sub_text, sub_vert, sub_kind, aspect, skip_small_scene)
                    )
                    mode = "settle" if need_settle else ("recheck" if need_check else "none")
                sub_key = (ei, si)
                entries.append((sub_key, mode, evs, sub_ev, sub_local, sub_text, sub_kind, sub_box, score, is_extra, base_rect))
                if need_check and frame.img is not None:
                    extra_cands = [
                        ve.get("text_local", ve["text"]) for ve, vb in (visible or ())
                        if ve["id"] not in ev_ids and not ve.get("prefiltered") and _covered(sub_box, vb) >= 0.75
                    ]
                    cname = f"{key}_{sub_ev['id']}"
                    p = frame.crop(sub_box, cname)
                    want_dual = (not sub_local) or (score >= TRUST_LOCAL and _fold(sub_text) != _fold(sub_local))
                    t2 = _second_static_t(sub_ev, t, all_events) if want_dual else None
                    extra = (t2, sub_box, cname) if t2 is not None else None
                    if p:
                        recheck_jobs.append(((frame_tag, "g", sub_key), p, [sub_text, sub_local, *extra_cands], None, extra))
            continue
        text = "\n".join(it["text"] for it in its)
        valid_kinds = [it for it in its if it.get("kind") in ("caption", "scene")]
        kind = max(valid_kinds, key=lambda it: _area(it["box"]))["kind"] if valid_kinds else max(its, key=lambda it: _area(it["box"]))["kind"]
        box = _union([it["box"] for it in its])
        need_settle = _fold(text) != _fold(local) and (score >= TRUST_LOCAL or (kind == "caption" and full_sim(text, local) < 90))
        need_check = need_settle or _differs(text, local) or _doubt(text, local, score, kind) \
            or _needs_small_recheck(box, text, keep.get("vertical"), kind, aspect, skip_small_scene)
        mode = "settle" if need_settle else ("recheck" if need_check else "none")
        entries.append((ei, mode, evs, keep, local, text, kind, box, score))
        if need_check and frame.img is not None:
            crop_box = _union([box, *ev_boxes]) if ev_boxes else box
            extra_cands = [
                ve.get("text_local", ve["text"]) for ve, vb in (visible or ())
                if ve["id"] not in ev_ids and not ve.get("prefiltered") and _covered(crop_box, vb) >= 0.75
            ]
            cname = f"{key}_{keep['id']}"
            p = frame.crop(crop_box, cname)
            want_dual = score >= TRUST_LOCAL and _fold(text) != _fold(local)
            t2 = _second_static_t(keep, t, all_events) if want_dual else None
            extra = (t2, crop_box, cname) if t2 is not None else None
            if p:
                recheck_jobs.append(((frame_tag, "g", ei), p, [text, local, *extra_cands], None, extra))
    return entries


def _plan_unseen_crops(entries, frame, key, boxes, recheck_jobs, frame_tag, hide_boxes=()):
    """为模型整帧没读到的本地字提前裁好带红框的整帧与放大特写，并排入本批共享的 recheck_jobs。"""
    if frame.img is None:
        return
    for entry in entries:
        ei, mode, evs, keep, local = entry[:5]
        if mode == "unseen":
            r = _union([boxes[e["id"]] for e in evs])
            cname = f"{key}_{keep['id']}"
            p = frame.crop(r, cname)
            ctx = frame.marked(r, cname, hide=hide_boxes) if p else None
            if p:
                recheck_jobs.append(((frame_tag, "g", ei), p, [local], ctx))


def _dbnet_span_anchor(box, t, events, gone, unread):
    """若 VLM 确认的静态框 box 内已有覆盖其空间主体的本地 DBNet 非滚动文字检测框（已识字子块 + unread 未识字笔画框），
    返回这些文字检测框的联合在屏区间 (min_start, max_end)，防止 track_region 在高纹理静止背景上向外盲扩数秒。"""
    hits = []
    for e in events or ():
        if e["id"] in gone or e.get("moving") or e.get("dropped") == "logo":
            continue
        r = e.get("crop_rect") or e["rect"]
        if e["start"] - NEAR_T <= t <= e["end"] + NEAR_T and _covered(box, r) >= 0.65:
            hits.append((e["start"], e["end"], r))
    for u in unread or ():
        r = u.get("rect")
        if r and u["start"] - NEAR_T <= t <= u["end"] + NEAR_T and _covered(box, r) >= 0.65:
            hits.append((u["start"], u["end"], r))
    if not hits:
        return None
    ub = _union([r for _, _, r in hits])
    bw, bh = max(1e-6, box[2] - box[0]), max(1e-6, box[3] - box[1])
    if (ub[2] - ub[0]) < 0.5 * bw or (ub[3] - ub[1]) < 0.5 * bh:
        return None
    s0 = min(s for s, _, _ in hits)
    e0 = max(e for _, e, _ in hits)
    for e in events or ():
        if e["id"] in gone or e.get("moving") or e.get("dropped") == "logo":
            continue
        r = e.get("crop_rect") or e["rect"]
        if s0 - 0.3 <= e["start"] <= e0 + 0.3 and _covered(box, r) >= 0.65:
            s0, e0 = min(s0, e["start"]), max(e0, e["end"])
    return round(s0, 3), round(e0, 3)


def _apply_frame_groups(entries, boxes, short, aspect, video, t, n, rechecks, frame_tag, events=(), gone=(), unread=(),
                        lock_local=False, vlm_box=False, split_added=None, frame=None, key="", workdir=None):
    """按原顺序把并发特写复核结果写回各组，并做超框补找时间。"""
    from ..sources.ocr import _zone, tight_rect, track_region

    for entry in entries:
        ei, mode, evs, keep, local, text, kind, box, score = entry[:9]
        is_split_extra = entry[9] if len(entry) > 9 else False
        split_base_rect = entry[10] if len(entry) > 10 else None
        g = rechecks.get((frame_tag, "g", ei), {})
        n["recheck"] += bool(g)
        if mode == "unseen":
            raw_close = (g.get("text") or "").strip() if g else ""
            if g:
                keep["text_local"] = local
            if truncated(raw_close, local):
                short.append(keep)
                g = {"kind": g["kind"]} if g.get("kind") else {}
            if lock_local and g.get("text") and max(e.get("score", 0) for e in evs) >= TRUST_LOCAL:
                g["text"] = _keep_local(g["text"], "", local)  # 锁本地模式下：只有特写一次读法，本地有把握的字照留
            _apply(keep, g)
            keep["lines"] = len([ln for ln in keep["text"].split("\n") if ln.strip()]) or 1
            chk = _caption_ocr_check(keep["text"], "", raw_close, local, keep.get("kind"), unseen=True)
            if chk:
                keep["ocr_check"] = chk
            continue
        first_text = text
        close = None
        sure = True
        if mode == "settle":
            close = g.get("text") or ""
            text, sure = _settle(text, close, local, score, keep.get("moving"), lock_local=lock_local)
            if not sure:
                keep["unverified"] = True
            elif text == local and _fold(local) != _fold(close):
                n["kept_local"] += 1
        elif mode == "recheck":
            close = g.get("text") or ""
            if close:
                text = close
        if local and truncated(text, local):  # 这一帧字还没出全（逐字出现的字幕）：换一帧再问
            short.append(keep)
            if kind in ("caption", "scene"):
                keep["kind"] = kind
            if is_split_extra and split_added is not None:
                split_added.append(keep)
            continue
        _apply(keep, {"text": text, "kind": kind})
        keep["lines"] = len([ln for ln in keep["text"].split("\n") if ln.strip()]) or 1
        chk = (
            _caption_ocr_check(keep["text"], first_text, close, local, keep.get("kind"), sure=sure)
            if close is not None else None
        )
        if chk:
            keep["ocr_check"] = chk
        else:
            keep.pop("ocr_check", None)
        if split_base_rect is not None:
            mine_box = [round(v, 4) for v in split_base_rect]
            chosen = mine_box if (_clipped(box, text, keep.get("vertical"), aspect)
                                  and not _clipped(mine_box, text, keep.get("vertical"), aspect)) else [round(v, 4) for v in box]
            keep["rect_local"] = mine_box
            keep["rect"] = keep["crop_rect"] = keep["snap_rect"] = chosen
            keep["pieces"] = [[*chosen, keep["text"]]]
            keep["zone"] = _zone(chosen, keep.get("vertical"))
            if is_split_extra:
                if frame is not None and frame.img is not None and workdir:
                    p = frame.crop(chosen, f"{key}_{keep['id']}_thumb")
                    if p:
                        dst = os.path.join(workdir, "crops", f"{keep['id']}.jpg")
                        shutil.copyfile(p, dst)
                        keep["crop"] = os.path.relpath(dst, workdir).replace("\\", "/")
                if split_added is not None:
                    split_added.append(keep)
        elif not keep.get("moving"):
            # 几何真相边界：默认本地已覆盖全部文字时以 DBNet 像素级框（mine_box）为准；
            # 开启 refine_vlm_box 或 VLM 补出本地漏字时采用 VLM 框（若单帧框异常压扁则自动回退本地框）。
            mine_box = [round(v, 4) for v in _union([boxes[e["id"]] for e in evs])]
            expanded = _vlm_expanded(text, local)
            if vlm_box or expanded:
                chosen = [round(v, 4) for v in (
                    mine_box if (_clipped(box, text, keep.get("vertical"), aspect)
                                 and not _clipped(mine_box, text, keep.get("vertical"), aspect)) else box
                )]
                if expanded and _covered(mine_box, chosen) < 0.6:
                    # 本地只认出这块字的一小部分（花字标题），认出的那一小块常常只闪了一下，时间也不全：
                    # 按模型的框回原视频前后找这块字待了多久，和本地的时间合起来；同时记下 start_local 供 fold_dups 识别逐行渐显
                    keep.setdefault("start_local", keep["start"])
                    start, end = track_region(str(video), t, chosen, aspect)
                    start, end = max(start, keep["start"] - RETIME_MAX), min(end, keep["end"] + RETIME_MAX)
                    keep["start"], keep["end"] = round(min(keep["start"], start), 3), round(max(keep["end"], end), 3)
                    n["retimed"] += 1
            else:
                tight = (tight_rect(keep.get("pieces") or [], local, text)
                         if len(_fold(text)) < len(_fold(local)) and keep.get("pieces") else None)
                chosen = [round(v, 4) for v in tight] if tight else mine_box
            keep["rect_local"] = mine_box
            keep["rect"] = keep["snap_rect"] = chosen
            keep["zone"] = _zone(chosen, keep.get("vertical"))
        if (keep.get("dropped") == "junk" and keep.get("kind") == "caption" and norm(keep.get("text") or "")
                and ((keep["end"] - keep["start"]) >= 1.0
                     or (keep.get("zone") == "bottom" and abs((keep["rect"][0] + keep["rect"][2]) / 2 - 0.5) < 0.12))):
            keep.pop("dropped", None)
            keep.pop("prefiltered", None)


def _plan_frame_misses(frame, key, misses, only, events, gone, added, W, H, aspect, t, recheck_jobs, frame_tag,
                       skip_small_scene=False):
    """筛选一帧内本地 OCR 漏掉的字，并将需要截特写确认的候选排入本批共享的 recheck_jobs。"""
    cands = []
    for mi, it in enumerate(misses):
        b = it["box"]
        if max(b[2] - b[0], b[3] - b[1]) < TINY_MISS:
            continue
        if only and not any(overlap(b, r) >= MATCH for r in only):
            continue  # 专门看本地认不出字的那块地方：别处的字（背景里的招牌…）本地都没找到过，不补
        if any(overlap(b, e["rect"]) >= MATCH and e["start"] <= t <= e["end"] for e in added):
            continue  # 前面的画面时刻已经补过这块字
        if any(e["start"] <= t <= e["end"] and overlap(b, e.get("crop_rect") or e["rect"]) >= MATCH
               for e in events if e["id"] not in gone):
            continue  # 本地有（滚动的字这一刻的框对不上，按整段范围算）
        late = next((e for e in events if e["id"] not in gone and e["start"] - NEAR_T <= t <= e["end"] + NEAR_T
                     and overlap(b, e.get("crop_rect") or e["rect"]) >= MATCH and sim(it["text"], e["text"]) >= 80), None)
        if late:
            # 本地也有这块字，只是隔一下才认出来（刚淡入、本地按间隔取帧）：不另补一条（另补的那条找不到时间时
            # 按前后各 1 秒算，字没出来译文就先出来了），本地那条的时间放宽到这一刻
            late["start"], late["end"] = round(min(late["start"], t), 3), round(max(late["end"], t), 3)
            continue
        vertical = (b[3] - b[1]) * H > 1.5 * (b[2] - b[0]) * W and len(norm(it["text"])) > 1
        text, kind = it["text"], it["kind"]
        if (kind == "caption" or _needs_small_recheck(b, text, vertical, kind, aspect, skip_small_scene)) and frame.img is not None:
            p = frame.crop(b, f"{key}_m{mi}")
            if p:
                recheck_jobs.append(((frame_tag, "m", mi), p, [text]))
        cands.append((mi, b, vertical, text, kind))
    return cands


def _apply_frame_misses(frame, key, cands, events, gone, added, aspect, video, workdir, t, n, rechecks, frame_tag,
                        skip_small_scene=False, unread=()):
    """按原顺序确认一帧内漏检候选项，补进 added 并回视频确定起止时间。"""
    from ..sources.ocr import _zone, track_region

    for mi, b, vertical, text, kind in cands:
        if any(overlap(b, e["rect"]) >= MATCH and e["start"] <= t <= e["end"] for e in added):
            continue
        if any(e["start"] <= t <= e["end"] and overlap(b, e.get("crop_rect") or e["rect"]) >= MATCH
               for e in events if e["id"] not in gone):
            continue
        late = next((e for e in events if e["id"] not in gone and e["start"] - NEAR_T <= t <= e["end"] + NEAR_T
                     and overlap(b, e.get("crop_rect") or e["rect"]) >= MATCH and sim(text, e["text"]) >= 80), None)
        if late:
            late["start"], late["end"] = round(min(late["start"], t), 3), round(max(late["end"], t), 3)
            continue
        g = rechecks.get((frame_tag, "m", mi), {})
        n["recheck"] += bool(g)
        miss_check = None
        if kind == "caption":
            # 有证据才补：本地一个字都没认出的地方，整帧读到的字幕要截特写再读一遍：
            # - 特写完全看不出字（空串）说明可能是复杂纹理上的整帧幻觉，不补；
            # - 特写确实也认出了真实文字、只是与整帧字迹略有出入（如艺术草书标题、异体字或框边微裁），补入并挂待确认标记请人工核对。
            close_miss = (g.get("text") or "").strip()
            if not norm(close_miss):
                n["unconfirmed"] += 1
                log(f"  {t:.1f}s 整帧读到「{text.replace(chr(10), ' / ')}」，特写读成「」，不补")
                continue
            if _same(close_miss, text):
                text = close_miss
            else:
                chosen = close_miss if len(norm(close_miss)) >= len(norm(text)) else text
                alt_miss = text if chosen == close_miss else close_miss
                miss_check = {
                    "alt": alt_miss,
                    "reason": f"本地漏检的画面字幕，整帧读为「{_inline_text(text)}」、特写读为「{_inline_text(close_miss)}」，请对照画面确认",
                }
                log(f"  {t:.1f}s 整帧读到「{text.replace(chr(10), ' / ')}」，特写读成「{close_miss.replace(chr(10), ' / ')}」，保留并标记待确认")
                text = chosen
        elif _needs_small_recheck(b, text, vertical, kind, aspect, skip_small_scene):
            text = g.get("text") or text
        start, end = track_region(str(video), t, b, aspect)
        anchor = _dbnet_span_anchor(b, t, events, gone, unread)
        if anchor is not None:
            start = round(max(start, min(t, anchor[0]) - 0.8), 3)
            end = round(min(end, max(t, anchor[1]) + 0.8), 3)
            if end - start < 1.0 <= anchor[1] - anchor[0] <= 10.0:
                start = round(min(start, anchor[0]), 3)
                end = round(max(end, anchor[1]), 3)
        else:
            bh = max(1e-6, b[3] - b[1])
            moving_peers = sum(
                1 for e in events
                if e["id"] not in gone and e.get("moving") and e["start"] - 1.0 <= t <= e["end"] + 1.0
                and (min(b[3], e["rect"][3]) - max(b[1], e["rect"][1])) >= 0.5 * bh
            )
            if moving_peers >= 2:
                start = round(max(start, max(0.0, t - 2.0)), 3)
                end = round(min(end, t + 2.0), 3)
        ev = {"id": f"v{len(added) + 1}", "start": start, "end": end, "text": text, "text_local": "",
              "rect": b, "vertical": vertical, "lines": len([ln for ln in text.split("\n") if ln.strip()]) or 1,
              "zone": _zone(b, vertical), "score": 1.0, "crop_rect": b, "snap_t": round(t, 3), "snap_rect": b,
              "pieces": [[*b, text]], "found_by": "vlm",
              **({"kind": kind} if kind in ("caption", "scene") else {}),
              **({"ocr_check": miss_check} if miss_check else {})}
        p = frame.crop(b, f"{key}_v{len(added) + 1}")
        if p:
            dst = os.path.join(workdir, "crops", f"{ev['id']}.jpg")
            shutil.copyfile(p, dst)
            ev["crop"] = os.path.relpath(dst, workdir).replace("\\", "/")
        added.append(ev)
        log(f"  补出本地漏掉的字（{start:.1f}–{end:.1f}s）：{text.replace(chr(10), ' / ')}")


def _frames_loop(llm, events, moments, times, chunk, video, W, H, aspect, width, regions, frame_dir, read_dir,
                 gone, added, short, n, workdir, hints=None, workers=1, skip_small_scene=False, unread=(),
                 lock_local=False, vlm_box=False, split_added=None):
    from ..sources import media
    from .client import FatalLLMError

    dead_batches = 0
    last_api_err = None
    for ci in range(0, len(times), chunk):
        part = times[ci:ci + chunk]
        got = media.grab_frames(str(video), part, frame_dir, width=W, exact=True, quality=2)
        frames = [_Frame(got.get(round(t, 3)), read_dir, width, mask=regions) for t in part]
        keys = [f"{round(t * 1000):09d}" for t in part]
        read_jobs = [(i, frames[i].scaled(keys[i])) for i in range(len(part)) if frames[i].img is not None]

        def read_one(job):
            _, scaled_path = job
            try:
                return llm.chat_json(READ_SYSTEM, "这是画面。",
                                     images=[{"path": scaled_path, "label": "画面", "detail": "high"}]), None
            except (Cancelled, FatalLLMError):
                raise
            except Exception as ex:
                return None, ex

        completed = 0

        def on_read(_idx, _res):
            nonlocal completed
            completed += 1
            progress(ci + 0.5 * len(part) * (completed / max(1, len(read_jobs))), len(times), "复核")

        progress(ci, len(times), "复核")
        read_results = parallel_map(read_jobs, read_one, workers, on_done=on_read)
        raw_by_idx = {i: res for (i, _), res in zip(read_jobs, read_results)}
        batch_errs = [err for _, err in read_results if err is not None]
        batch_all_api_err = bool(read_jobs) and len(batch_errs) == len(read_jobs)
        if batch_all_api_err:
            dead_batches += 1
            last_api_err = batch_errs[-1]
        elif read_jobs:
            dead_batches = 0

        # 阶段 2：按时间顺序匹配整批 12 帧的整帧结果，统一规划跨帧待复核特写
        plans, recheck_jobs = [], []
        for ti, t in enumerate(part):
            check_cancel()
            mine_events = [e for e in moments[t] if e["id"] not in gone]
            frame, key = frames[ti], keys[ti]
            if frame.img is None:  # 截不出画面：这几条保持本地结果
                for e in mine_events:
                    e["text_local"] = e["text"]
                continue
            raw, err = raw_by_idx[ti]
            frame_ok = False
            if err is not None:
                n["api_err"] += 1
                last_api_err = err
                n["last_err"] = str(err)
                if batch_all_api_err:
                    log(f"  {t:.1f}s 这一帧复核失败（{err}）")
                else:
                    log(f"  {t:.1f}s 这一帧复核失败（{err}），逐条截特写复核")
                items = None
            else:
                try:
                    items = read_items(raw, regions)
                    frame_ok = True
                    n["frames_ok"] += 1
                except (Cancelled, FatalLLMError):
                    raise
                except Exception as ex:
                    log(f"  {t:.1f}s 这一帧复核失败（{ex}），逐条截特写复核")
                    items = None
            visible = [(e, b) for e in events if e["id"] not in gone and (b := box_at(e, t)) is not None]
            mine = {e["id"] for e in mine_events}
            if items is None:
                groups, misses = [([e], []) for e in mine_events], []
            else:
                n["read"] += len(items)
                groups, misses = match_moment(items, visible, mine)
            boxes = dict((e["id"], b) for e, b in visible)
            g_entries = _plan_frame_groups(frame, key, groups, gone, aspect, n, recheck_jobs, ti,
                                           skip_small_scene=skip_small_scene, frame_ok=frame_ok,
                                           visible=visible, boxes=boxes, t=t, all_events=events, vlm_box=vlm_box)
            if not batch_all_api_err:
                seen_boxes = [it["box"] for it in (items or ()) if it.get("box")]
                _plan_unseen_crops(g_entries, frame, key, boxes, recheck_jobs, ti, hide_boxes=seen_boxes)
            m_cands = _plan_frame_misses(frame, key, misses, (hints or {}).get(t), events, gone, added, W, H, aspect, t,
                                         recheck_jobs, ti, skip_small_scene=skip_small_scene)
            plans.append((ti, t, frame, key, boxes, g_entries, m_cands))

        if batch_all_api_err and dead_batches >= 2:
            shutil.rmtree(frame_dir, ignore_errors=True)
            raise RuntimeError(
                f"视觉复核接口连续多批全部失败（已失败 {n['api_err']} 帧，已成功 {n['frames_ok']} 帧均已缓存），"
                f"已中止复核以保护后续翻译效果；待接口恢复后重试即可续跑：{last_api_err}"
            )

        # 为长停留静态画面字批量补截第二时刻特写（优先复用本批已截整帧，其余合并为单次 grab_frames）
        extra_ts = sorted({round(j[4][0], 3) for j in recheck_jobs if len(j) > 4 and j[4] is not None})
        extra_frames = {}
        need_grab = []
        for t2 in extra_ts:
            near_idx = next((idx for idx, pt in enumerate(part) if abs(pt - t2) <= 0.12 and frames[idx].img is not None), None)
            if near_idx is not None:
                extra_frames[t2] = frames[near_idx]
            else:
                need_grab.append(t2)
        if need_grab:
            got_extra = media.grab_frames(str(video), need_grab, frame_dir, width=W, exact=True, quality=2)
            for t2 in need_grab:
                f2 = _Frame(got_extra.get(round(t2, 3)), read_dir, width, mask=regions)
                if f2.img is not None:
                    extra_frames[t2] = f2
        resolved_jobs = []
        for j in recheck_jobs:
            job_key, p1, cands = j[0], j[1], j[2]
            ctx = j[3] if len(j) > 3 else None
            extra = j[4] if len(j) > 4 else None
            paths = p1
            if extra is not None:
                t2, r2, cname = extra
                f2 = extra_frames.get(round(t2, 3))
                p2 = f2.crop(r2, f"{cname}_t2") if f2 is not None else None
                if p2:
                    t1 = part[job_key[0]]
                    paths = [p1, p2] if t1 <= t2 else [p2, p1]
            resolved_jobs.append((job_key, paths, cands, ctx))

        # 阶段 3：把这一批 12 帧里的所有特写打平并发请求，同时持续更新复核进度
        rc_done = 0

        def on_rc(_idx, _res):
            nonlocal rc_done
            rc_done += 1
            progress(ci + 0.5 * len(part) + 0.5 * len(part) * (rc_done / len(resolved_jobs)), len(times), "复核")

        rc_errors = []
        rc_results = parallel_map(
            resolved_jobs,
            lambda j: _recheck_path(llm, j[1], j[2], rc_errors, ctx_path=j[3]),
            workers,
            on_done=on_rc,
        )
        if rc_errors:
            n["recheck_err"] += len(rc_errors)
            n["last_err"] = str(rc_errors[-1])
        rechecks = {job[0]: res for job, res in zip(resolved_jobs, rc_results)}

        # 阶段 4：严格按原时间顺序写回特写结果、补出漏检与重找时间
        for ti, t, frame, key, boxes, g_entries, m_cands in plans:
            check_cancel()
            _apply_frame_groups(g_entries, boxes, short, aspect, video, t, n, rechecks, ti,
                                events=events, gone=gone, unread=unread, lock_local=lock_local,
                                vlm_box=vlm_box, split_added=split_added, frame=frame, key=key, workdir=workdir)
            _apply_frame_misses(frame, key, m_cands, events, gone, added, aspect, video, workdir, t, n, rechecks, ti,
                                skip_small_scene=skip_small_scene, unread=unread)
        progress(ci + len(part), len(times), "复核")
        shutil.rmtree(frame_dir, ignore_errors=True)


def _refine_crops(llm, events, todo, workdir, batch, workers=1):
    """没有原视频：一批几张识别时截的特写，附本地 OCR 参考。"""
    from .client import FatalLLMError

    batch = max(1, int(batch))
    batches = [todo[i:i + batch] for i in range(0, len(todo), batch)]

    def ask_batch(idx_group):
        bi, group = idx_group
        paths = [os.path.join(workdir, e["crop"]) for e in group]
        try:
            return _ask(llm, group, paths)
        except (Cancelled, FatalLLMError):
            raise
        except Exception as ex:
            log(f"  第 {bi + 1} 批复核失败（{ex}），逐条单独复核")
            return _ask_each(llm, group, paths)

    done_items = 0

    def on_done(idx, _res):
        nonlocal done_items
        done_items += len(batches[idx])
        progress(done_items, len(todo), "复核", every=0)

    progress(0, len(todo), "复核", every=0)
    results = parallel_map(list(enumerate(batches)), ask_batch, workers, on_done=on_done)
    ok_crops = 0
    for group, got in zip(batches, results):
        for e, g in zip(group, got):
            if g:
                e["text_local"] = e["text"]
                ok_crops += 1
            _apply(e, g)
    if todo and ok_crops < len(todo):
        raise RuntimeError(
            f"视觉复核有 {len(todo) - ok_crops} 条特写因接口报错未能完成（已成功 {ok_crops} 条均已缓存），"
            f"已暂停后续流程以保护识别与翻译效果；待接口恢复后重试即可续跑"
        )
    return events


def _retry_short(llm, short, workdir, video, batch, fps, workers=1):
    """截图那一帧字还没出全：换字最完整的那一帧、截宽一点重新截图，再复核一次。
    重截不了 / 再问失败时保留本地 OCR 的完整文字（宁可有错字也不能少半句，翻译时大模型还会结合上下文纠正）。"""
    from ..sources.ocr import crop_at
    from .client import FatalLLMError

    log(f"  {len(short)} 条截图里的字没出全（逐字出现的字幕），换一帧重新截图复核")
    ready = []
    for e in short:
        check_cancel()
        path = os.path.join(workdir, "crops", f"{e['id']}_full.jpg")
        # 跟着说话逐字出现的字幕最后一帧最完整（end 是最后一次识别到再加半帧）；
        # 旧项目没记下最完整时的框，截整条横带（竖排截整列），文字往哪边长都截得到
        t = e["snap_t"] if e.get("snap_t") is not None else e["end"] - 0.5 / max(0.1, fps)
        box = dict(e)
        if not e.get("crop_rect"):
            x0, y0, x1, y1 = e["rect"]
            box["crop_rect"] = [x0, 0.0, x1, 1.0] if e.get("vertical") else [0.0, y0, 1.0, y1]
        if video and crop_at(video, box, t, path):
            e["crop"] = os.path.relpath(path, workdir).replace("\\", "/")
            ready.append(e)
    batches = [ready[i:i + batch] for i in range(0, len(ready), batch)]

    def ask_short(group):
        paths = [os.path.join(workdir, e["crop"]) for e in group]
        try:
            return _ask(llm, group, paths)
        except (Cancelled, FatalLLMError):  # 停止按钮 / 配置错误：不能吞掉
            raise
        except Exception as ex:
            log(f"  重截特写整批复核失败（{ex}），逐条单独复核")
            return _ask_each(llm, group, paths)

    short_failed = 0
    for group, got in zip(batches, parallel_map(batches, ask_short, workers)):
        for e, g in zip(group, got):
            if not g:
                short_failed += 1
                continue
            prev_kind = e.get("kind")
            # 还是半截：几行字幕先后出现、没有哪一帧同时有全部的字。本地识别把各帧的字都记下了，置信度高就信本地的
            if truncated(g.get("text") or "", e["text_local"]) and e.get("score", 0) >= 0.95:
                if prev_kind not in ("caption", "scene") and g.get("kind") in ("caption", "scene"):
                    e["kind"] = g["kind"]
                continue
            if prev_kind in ("caption", "scene"):
                g = {k: v for k, v in g.items() if k != "kind"}
            _apply(e, g)
    if short_failed:
        raise RuntimeError(
            f"视觉复核有 {short_failed} 条重截特写因接口报错未能完成，已中止流程（不回退本地 OCR）；"
            f"待接口恢复后重跑即可续跑"
        )
