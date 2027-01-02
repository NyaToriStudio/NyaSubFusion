"""流水线：probe → audio → subs → asr → ocr → ocr_refine → align → fuse → translate → annotate → render。

每一步的结果存在 `<stem>.nyasub/stages/<步骤>.json`，旁边的 `.fp` 记录指纹：
    输入指纹 = hash(算法版本 + 相关配置 + 额外输入（文件大小/时间等）+ 上游各步的输出指纹)
    输出指纹 = hash(这一步的结果内容)
输入指纹没变就直接复用；上游重跑但结果内容没变时，下游也不用重跑。
"""
import copy
import os
import re
import time
from dataclasses import dataclass, field

from .. import env, lang
from ..env import emit, log, progress
from . import config as config_mod
from .store import ProjectDir, digest, file_stamp, load_json, save_json
from .edits import normalize as normalize_edits

STAGES = ["probe", "audio", "subs", "asr", "ocr", "ocr_refine", "align", "fuse", "organize", "translate", "annotate", "render"]
ALIASES = {"merge": "fuse", "extract": "audio"}
_ANN_CACHE = {}  # (语言, 分词版本, 读音词典指纹, 文字) → 注音结果（见 _annotate）
_RUBY_CACHE = {}  # (ocr_refine 路径, mtime_ns, size, src, aspect) → 整理后的画面字列表
# 不改变原文/译文/时间/类型/来源的字段：审校修改时可直接增量更新 annotate，跳过全集重算
FAST_EDIT_FIELDS = frozenset({
    "review", "align", "text_align", "pos", "move_offset", "vertical",
    "show_orig", "layout", "style_override", "near", "delete", "auto_edits",
})
VIDEO_EXTS = (".mp4", ".mkv", ".ts", ".m2ts", ".mts", ".avi", ".mov", ".webm", ".flv", ".wmv", ".mpg", ".mpeg")
AUDIO_EXTS = (".mp3", ".wav", ".flac", ".m4a", ".aac", ".ogg", ".opus")


@dataclass
class Options:
    until: str = "render"
    redo: set = field(default_factory=set)  # 要重做的步骤名或 "all"；另可加 "no_cache"（这些步骤不用请求缓存）、"clear_edits"（清掉手动修改）
    subs_path: str | None = None     # None = 按配置；"none" = 不用字幕
    translate: str | None = None     # 覆盖 llm.mode
    config_path: str | None = None
    workdir: str | None = None


class Waiting(Exception):
    """翻译任务已导出，等外部助手完成。"""


Cancelled = env.Cancelled  # 用户取消：语音识别、画面字识别、大模型请求、输出视频都会在循环里及时停下


@dataclass
class StageDef:
    deps: list
    keys: list
    version: int = 1


DEFS = {
    "probe": StageDef([], [], version=4),  # v4：自动识别片头无 PMT、延迟出现的 ARIB 字幕流；v3：记录字幕流的真实 stream index，识别 ARIB-TTML subtitle 流
    "audio": StageDef(["probe"], []),
    "subs": StageDef(["probe"], ["subs.enabled", "subs.ruby_size_ratio", "subs.track"], version=2),  # v2：按 ARIB STD-B62 12 字节 MFU 头重组 MMTP 分片（0x40/0x80/0xC0），修复 .ts 封装下超 1402B 双行/注音广播字幕解析丢失
    "asr": StageDef(["audio"], ["asr.enabled", "asr.model", "asr.beam_size", "asr.vad", "asr.vad_threshold",
                                "project.source"]),
    "ocr": StageDef(["probe"], ["ocr.enabled", "ocr.fps", "ocr.height", "ocr.det_model", "ocr.rec_model",
                                "ocr.min_score", "ocr.min_duration", "ocr.max_gap", "ocr.persistent_seconds",
                                "ocr.regions", "ocr.skip_static"], version=2),  # v2：低分有字迹候选框（单字 0.45~0.90、多字 0.45~min_score，稳定 >=1.0s）与被 _build_events 淘汰的孤立单帧 dets 统一并回 unread 交整帧视觉复核（纯 0 分无字框维持 >=1.5s），并修复空帧 eng.unread/raw_rects 状态残留
    "ocr_refine": StageDef(["ocr"], ["ocr.refine", "llm.vision_model", "llm.model"], version=13),  # v13：滚动字幕全景拼接（refine_scroll）提取 2D 正交梯度笔画掩码并在组间宽空白处切分（避免切破「职务　姓名」组内列间距），Band 归属改按有效图像区未占用笔画像素量加权匹配（兼顾跨切缝连续折行缝合），并收紧写出单条真实笔画上下沿 item_band；v12：unseen 漏检重问生成红框整帧参考图时自动涂暗遮挡同帧已检出的其他非重叠文字框（不影响第一步正常整帧识别），防止特写模糊时模型偷瞄串读底部亮白字幕；v11：漏检/unread 补出项在风雪等动态背景上合并 _dbnet_span_anchor 实测笔画在屏下界，防止 track_region 过早截断 <1.0s；v10：refine_vlm_box 默认开启（走整帧大模型默认直接采用大模型分块与位置框），match_moment 源头隔离动静轨迹与角落无关背景框防止混组或冒领静止标题，_merge_into 同步合并 text_local，静态 caption 标题块不因混入单个无 scroll 的移动背景碎片锁死 fold_dups 去重；v9：强化只看真实笔画、禁止按背景景物联想猜字与排除瓦片/格栅等几何纹理提示词，对整帧已确认为 kind=caption 但模型自身两次复核字迹不一致或特写模糊未看清的画面字记录 ocr_check 待人工确认；v8：静态画面字整帧采样改取避开首尾淡入与叠化交叠的稳定中段时刻、长停留静态字支持前后双时刻特写对比抗动态背景干扰、新增 refine_vlm_box 开关支持采用大模型分块与位置框（移动字幕保持单帧锁定不变）；v7：kind（caption / scene）严格由整帧画面权威判定——整帧已检出项的特写复核仅核对文字笔画、绝不改写 kind，整帧未检出项（unseen）同步附带红框标注整帧与放大特写联合判定，VLM 确认为 caption 的常驻短词同步清除预筛 junk 残留；v6：整帧复核默认宽度升至 1920（不超原片分辨率），默认采用整帧+4K特写确认的模型结果（可选 refine_lock_local 开关退回锁本地），特写取并集框并附同框全部可见子框候选，提示词规范同屏独立分块、块内自然读序及逐字忠实印字防脑补；v5：移动的字框里不算已经移出画面的块（框不再撑到画面边上）；模型的框扁得装不下那几个字（只框了「回せ回せ回せ」下面一条）时用本地的框；模型读出的字大半落在排除区（外扩一圈）里也排除、特写里把排除区涂黑（台标「新日本風土記 私の居場所」读偏了一点、或被截进大框的特写，混进了别的框）；v3：按整帧画面让模型自己读，再和本地对上；v4：也看本地找到位置但认不出字的地方（本地截图方式见 llm/refine_crop）
    # v2：截图里字没出全（渐入动画）时换一帧重新截图复核，不再把画面字截成半句
    "align": StageDef(["subs", "asr"], ["fusion.auto_sync"], version=4),  # v4：多人同屏字幕拆分（split_speakers）升级为多信号综合置信度 + 全局单调联合配对（结合词匹配度、前后停顿/标点子句边界、说话人切换、相邻字幕归属与软时间窗，杜绝短问句错抢前句句中重词）；v3：有逐字时间的语音段收到第一个 / 最后一个字上（段从块开头算起、拉长十几秒）；v2：语音段先修时间（asr.repair）
    "fuse": StageDef(["align", "ocr_refine", "asr"], ["fusion"], version=19),  # v19：_group_layout_cards 合并同生同灭卡片时将全量子块 pieces 与完整文字写入 ocr_marks（card_pieces / card_text），贯通 _text_rects 与编辑器画框（同块附属小字由 tight_rect._same_block 按纯几何版面关系保留，零语种硬编码）；v18：_join_split 增加双发声字音流判据（p 与 e 各自时段内先后完整念出两遍主干字音）与居中对称外扩重排几何判据（稳定停留 >=1.0s 后左右同步外扩换卡），防止接话/复述屏幕字（如「寒なった」→「寒なったね」）被当成打字机逐字渐显或断轨残片误吞；v17：将 ASR 连续字音流一对一单调额度核销统一前置贯穿至画面字与广播字幕的 dup_of 去重（并补齐跨段首/尾单音素交界衔接，兼容字幕 abc,def 对声音 abcd,ef 或 ab,cd,ef），严禁 1 条广播字幕既核销一次语音又跨发声删掉对应另一次未核销发声的画面字，并对另一次独立发声标记 distinct_from_subs 防 organize 误并；v16：在 ASR 读音词素轴上客观检测广播字幕（subs）因同期画面已有字而省掉句尾词的“缺字”场景（不依赖「…」等标点规矩：subs 自身末尾读音耗尽 + 同句连续未核销尾音被同期 ocr 读音印证），豁免该条 subs 自身的挂屏覆盖与 4 字切片门槛，标注 completes_sub 并挂载完整原声 asr_hint；v15：彻底取消规则层凭画面字（ocr）预先核销删除语音（asr），仅由官方广播字幕（subs）在 ASR 轴上做一对一核销与未覆盖半句切片，画面字与语音的共存（info）或合并去重（dialogue）统一交由带画面的 organize 裁决，物理根绝说明字误吞旁白/对话；v14：先执行同位同文接力/重叠缝合（_join_split）再运行 _drop_misread，并为 _drop_misread 增加面积与时长单向约束，彻底杜绝短小残框反向双杀完整片名主框；v13：_match_asr 引入多语言实词双向对等度（LanguagePack.content_key）与话轮落入包裹度，正确识别短答补充虚词（「大阪。」→「大阪から」、"Osaka."→"From Osaka"）并区分字幕挂屏阅读停留尾段，防止后半程接话人抢走说话人标签；v12：经整帧确认为 kind=caption 且整帧与特写均读出字迹但有出入的存疑画面字（ocr_check）不再静默丢弃，透传至整理与审校页提示确认；v11：经整帧确认为 kind=caption 的外文/数字叠加字幕（如过场英文标题、时刻表、角标）不再按 <=8 非本语字符误判为 junk 杂讯；v10：在 ASR 读音词素时间轴上对广播字幕与说话画面字做一对一单调额度核销（杜绝 1 条字幕抵消两句复述问候、已核销字幕不再吞相邻短句、半截覆盖自动按词素切出未覆盖半句）；v9：废除规则层 telop/info 预分类及画面字按时间占框吞语音，画面字统一为 src=ocr；v8：字幕/画面字统一向 ASR 对齐说话人与语音段归属，零歧义 dup_of、词级安全吸附、真实覆盖率判定与互补语音语序参考；v7：只有音乐记号的广播字幕（♬〜）只过滤广播字幕自身，不再屏蔽同时间段的 ASR（背景歌词或漏打对话正常放行）；v6：复核没作证 / 没复核过、本地也没把握、语音对不上的画面字不要；人名条和字幕连成一框的拆开；逐字出现的字幕前半截并进完整的那条；本地只认出乱码、模型读成旁边那条的按重复去掉；和招牌连成一框的两行字幕左对齐时，不居中的那行也救回来；底部居中的一整句采访字幕比语音短时照旧用字幕（v5 把它当成摘出的几个字丢了，换成听错的语音）；同一行字幕被识别切成前后两条的合成一条；v5：画面字只是语音里摘出的几个字（旁白“日本の伝統工芸をはじめ…”时的「伝統工芸」）时，整句语音单独成条，那几个字按重复去掉；没有广播字幕、和同时的画面字一个词都对不上的语音（标题卡下的“ぜひご覧ください”）单独成条，不再附为参考；v4：画面字只对上同时字幕的一小段（字幕“仮設。”、画面字“おれ仮設におった”）不再当重复丢掉；从背景框里救回的字幕行时间让开同一位置的另一条；v3：只有音乐记号的字幕（♬〜）不要；v2：标记“同时段字幕在说别的话”的画面字
    # 整理：几路来源合并成一条条字幕（多来源合并、纠错字、分类、丢杂字），只出原文（以前是“翻译”的一部分，翻译 v5 时拆出来）
    # v2：不再顺带翻译（要看译文才能定的合并、分屏放到翻译那一步）；v3：同样的话前后说了两遍（时间错开）各成一条
    "organize": StageDef(["fuse"], ["project.targets", "project.context", "project.synopsis", "llm.model", "llm.temperature",
                                    "llm.chunk_seconds", "llm.chunk_max_items"], version=16),
    # v16：对经 VLM 清晰确认（vlm_verified 且无 ocr_check）但被整理按语音/语境纠偏了局部错别字（如原片硬字幕打错「立抗ですね」→「立坑ですね」，排除纯假名转同音汉字、装饰副标裁剪与半句拼接）的条目，自动挂载 ocr_fixed（auto_edits）警告提示审校确认；
    # v15：配合 fuse v16，info 说明字保持独立显示，同时将因画面已有 info 说明字而省去句尾词的广播字幕（subs）与句尾缺字语音（completes_sub asr）合并补全为完整单屏句子（清除衔接处省字省略号与“｜”分屏，_timing 保留句尾补全语音使提前结束的字幕自然延续到尾词念完；同期为台词硬字幕时则归属硬字幕去重）；
    # v14：配合 fuse v15 取消画面字预删语音，对同期有画面字重合的语音标注客观「无自带字幕，同期有画面字」，明确 info 说明字与同期旁白/对话必须共存、说话台词硬字幕与同句语音合并时原文与时间轴均锚定画面硬字幕；
    # v13：规则 6 补充同块标题/Logo 内纯同名装饰音译/双语副标去重（严格排除台词句中掺杂词与带独立信息的外语说明）；
    # v12：明确语音条目重复丢弃边界——仅丢弃同一说话人同一轮发言内已被同期字幕覆盖/浓缩的原声与单字附和，保留不同说话人的接话反问/复述及同一人时间错开另起一遍的真实重复；
    # v11：将模型自身存疑的 caption 画面字（ocr_check）挂载为 auto_edits 供画面右上角提示核对（严守 invented 不采信本地 text_local）；
    # v10：整理前置扫描改为纯源语言提取（源语言概要、体裁与语体基调、专名正字与读音，不出目标语言译名 tr），物理隔绝未看画面盲定译名及概要污染；
    # v9：附带参考画面拼图时信任模型对同一视觉信息单元与独立对象标签的合并/分拆裁决，不再用盲几何规则 split_labels 事后强拆（无画面时保留兜底）；
    # v8：画面字去除易误导的「像台词 / 像说明」规则猜测标签，仅提供客观几何位置与字号尺度；
    # v7：整理阶段显示多轨说话人与原声语序参考，并在启用参考画面时附 3×3 缩略画面拼图辅助判断场景与类型；
    # v6：纯语音为主（无官方自带字幕 subs）时允许整理阶段按影视字幕阅读节奏对同一人连贯碎段做保守语义合屏；
    # v5：非纯 ASR 模式下也明确允许保留有意义的独白或背景歌词（标为 song）；v4：大模型整行漏抄了的字幕补回原文（「水鳥が快適に生息できる環境が／守られていると」只抄了第一行）
    "translate": StageDef(["organize"], ["project.targets", "project.context", "project.synopsis", "llm.model", "llm.temperature",
                                         "llm.chunk_seconds", "llm.chunk_max_items", "render.lang_options"], version=11),
    # v11：精翻（fine.py）与分段翻统一支持多模态场景定词 + new_terms 动态入表（自动融合 organize 提取的读音），放宽昵称强行同正名教条，整集定稿后按最终术语转写展示用概要；
    # v10：译文记忆 / 重复句一致性检查不再跳过短句（「ほ〜い」），译文记忆带前后句；术语核对按最长匹配、模型可拒绝、改完复查；
    #      后处理确认时带前后文、听原声标注和画面，自动改动记进 auto_edits（审校页可恢复 / 保留 / 采用）
    # v9：连接成分按目标语言的意群跨相邻屏安排，主要信息仍与原屏对应
    # v8：术语表 / 译文里夹着假名的（「ヘビトンボ幼虫（孙太郎）」）改成中文；术语核对（原“统一译名”）带上节目说明（生成术语表也带上，只对新整理的生效）
    # v7：不擅自补主语（旁白写成“我”、讲妻子的事写成“我”）
    # v6：只翻一次（普通翻译或分组按顺序翻），翻的时候可以把相邻几条合成一条；补翻、重新分段、拆长句从整理挪过来；参考画面用在这里
    # v5：合并、拆分、分类、丢杂字拆成单独的“整理”一步；这一步只管译文（分组翻、统一术语和译法、其余目标语言）
    # v4：原文照抄字幕的字；人名全部进术语表、各段沿用新译名、最后统一一遍
    # v3：“｜”只用来分屏、➡ 合句；没用进台词的画面字单独成条并补翻；名称用目标语言的常用名 / 学名
    # v2：没人说出来的画面字（标题、菜名）不和台词合并；说明类的位置框取所有来源的并集
    # 套用手动修改，再给原文和各译文注音（振假名、拼音…）
    "annotate": StageDef(["translate"], ["render.strip_marks"], version=14),  # v14：向滚动画面字关联字幕透传 scroll 运动几何元数据，供可选 ASS \move 同步滚动渲染；v13：info_geometry 排除跨卡常驻小角标对说明卡起止时间的拉长；v12：只有画面字、语音也没念的“旁白”改成说明；v11：画面上的振假名当读音参考；v10：字面的“\n”换回换行；v9：画面上也打着的字幕句不再显示原文；v8：画面字的框只算原文里有的那几块字；v7：落在同一条字幕中间的“｜”合回去；v6：去掉标成 drop 的条目；v5：重新翻译后手动修改按锚点 / 内容对到新条目；v4：原文按段判断是否已在画面上；v3：说明类位置、去掉“ / ”；v2：去掉 ➡、分段时间
    # 输出视频（可选）：用排版好的字幕文件封装 MKV / 压制硬字幕
    "mux": StageDef(["annotate"], ["render.video.keep_subs", "render.video.fonts"]),
    "burn": StageDef(["annotate"], ["render.video.encoder", "render.video.quality", "render.video.height",
                                    "render.video.bit_depth", "render.video.color_709",
                                    "render.video.extra_args", "render.video.extra_vf"]),
}
VIDEO_STAGES = ("mux", "burn")
# 4K 视频里带的是 2K 广播字幕：原生的 2K 字幕只会配 2K 视频，这多半是录制时把 4K 节目转成 .ts、字幕跟着从 4K 字幕转了一道。
# 片源的问题，软件不找补，只提醒（界面「输出 › 广播字幕原样」也有同样的提示）
CONVERTED_2K = ("注意：这个 4K 视频带的是 2K 广播字幕，多半是录制时从 4K 字幕（ARIB-TTML）转出来的："
                "符号（➡ ♬ ⚟）会显示成“〓”，每行的位置、说话人的颜色丢了，振假名会变成单独的一整行。"
                "建议换成保留 4K 原始字幕的片源（比如 .m2ts）")
STAGE_NAMES = {"probe": "读取视频信息", "audio": "提取音频", "subs": "读取字幕", "asr": "语音识别", "ocr": "画面字识别",
               "ocr_refine": "VLM 复核", "align": "字幕对时", "fuse": "规则融合", "organize": "整理", "translate": "翻译",
               "annotate": "注音", "render": "输出字幕文件", "mux": "封装 MKV", "burn": "压制硬字幕"}


def collect_inputs(paths):
    out = []
    for p in paths:
        if os.path.isdir(p):
            from ..render.video import is_output

            out += sorted(os.path.join(p, n) for n in os.listdir(p)
                          if n.lower().endswith(VIDEO_EXTS + AUDIO_EXTS) and not is_output(n))  # 跳过自己输出的视频
        elif os.path.isfile(p):
            out.append(p)
        else:
            log(f"找不到：{p}")
    return out


class Run:
    def __init__(self, video, cfg, opts: Options, config_files=()):
        self.cfg = cfg
        self.opts = opts
        self.proj = ProjectDir(video, opts.workdir)
        self.results = {}
        self.fps = {}           # 步骤 → {"in", "out"}
        self.ran = []           # 本次实际重跑的步骤
        self.src = None         # 解析后的源语言
        self.waiting = False    # 翻译任务已导出、等外部助手完成
        self.cancel = None      # threading.Event：设置后尽快停下（长步骤在循环里检查，见 env.check_cancel）
        self.written = []       # 本次输出的字幕：[(方案, 文件名)]
        self._video_profiles = None  # 这次输出视频指定的方案（None = 按配置）
        self.config_files = list(config_files)
        self._no_vision_eps = set()  # 本次运行中已确认不支持图片输入的接口 (kind, base_url, model)

    def _ep_key(self, purpose):
        ep = self.cfg.endpoint(purpose)
        return (ep.get("kind", "openai"), ep.get("base_url") or "", ep.get("model") or "")

    # ---------- 指纹 ----------
    def _fp_path(self, name):
        return self.proj.stage(name + ".fp")

    def _out_path(self, name):
        return self.proj.stage(name + ".json")

    def _extra(self, name):
        if name == "probe":
            return file_stamp(self.proj.video)
        if name == "subs":
            path = self._subs_file()
            return {"arg": self.opts.subs_path, "file": file_stamp(path) if path else None}
        if name == "ocr":  # 识别语言和实际用的模型（auto 时取决于有没有 GPU）都会影响结果
            models = None
            if self.cfg.ocr.det_model == "auto" or self.cfg.ocr.rec_model == "auto":
                from ..sources.ocr import resolve

                r = resolve(self.cfg.ocr.model_dump())
                models = [r["det_model"], r["rec_model"]]
            return {"lang": lang.get(self.src).ocr_lang if self.src else None, "models": models}
        if name == "annotate":
            ed = normalize_edits(load_json(self.proj / "edits.json", {}))  # 锚点、对不上的修改不影响结果，不算进指纹
            return {"src": self.src, "edits": digest({"cues": ed["cues"], "ops": ed["ops"]}),
                    "readings": digest(self._user_readings())}
        if name == "fuse":
            return {"src": self.src}
        if name == "asr":  # 人声分离 / 云端识别开着时才有（都关着时和以前的指纹一样，不会重新识别）
            d = {"vocals": self._separation_model(), "fill_gaps": 1, "v": 2} if self._separate() else {}  # v2：按原音频判断语言
            if self.cfg.asr.separate == "hybrid":
                d["hybrid"] = 1
            if self.cfg.asr.backend == "api":
                ep = self.cfg.endpoint("asr")
                from ..sources.asr_api import _is_openrouter_mai, chunk_seconds

                kind = self.cfg.asr.api_kind
                is_or_mai = (kind == "transcribe") and _is_openrouter_mai(ep)
                d["api"] = {"kind": kind, "base_url": ep["base_url"], "model": ep["model"],
                            **({"backend": ep["kind"]} if ep.get("kind", "openai") != "openai" else {}),
                            "chunk": chunk_seconds(self.cfg.asr.model_dump(), ep)}
                if kind == "gemini" and self.cfg.effort("asr"):
                    d["api"]["effort"] = self.cfg.effort("asr")
                if kind == "gemini" and self.cfg.asr.api_visual:
                    d["api"]["visual"] = float(self.cfg.asr.api_visual_interval or 5.0)
                if kind == "gemini":
                    d["api"]["keep_fillers"] = bool(self.cfg.asr.keep_fillers)
                elif (kind == "elevenlabs" or is_or_mai) and self.cfg.asr.keep_fillers:
                    d["api"]["keep_fillers"] = True
                if (kind == "elevenlabs" or is_or_mai) and not self.cfg.asr.api_diarize:
                    d["api"]["diarize"] = False
                if kind == "moss":
                    if not self.cfg.asr.moss_align_long:
                        d["api"]["moss_align_long"] = False
                    elif self.cfg.asr.align_engine != "auto":
                        d["api"]["align_engine"] = self.cfg.asr.align_engine
                if kind in ("transcribe", "elevenlabs", "moss") and self.cfg.asr.segment_mode != "auto":
                    d["api"]["segment"] = self.cfg.asr.segment_mode
                if kind == "gemini":
                    from ..sources.asr_api import ALIGN_V
                    from ..sources.forced_align import FORCED_ALIGN_V

                    if self.cfg.asr.api_timing_provider == "forced_align":
                        d["api"]["timing"] = ["forced_align", self.cfg.asr.align_engine, FORCED_ALIGN_V]
                    elif self.cfg.asr.api_timing_provider == "local":
                        t_fp = ["local", self.cfg.asr.model, ALIGN_V]
                        if self.cfg.asr.align_fallback:
                            t_fp += ["fallback", self.cfg.asr.align_engine, FORCED_ALIGN_V]
                        d["api"]["timing"] = t_fp
                    elif self.cfg.asr.api_timing_model.strip():
                        if self.cfg.asr.api_timing_provider:
                            tep = self.cfg.endpoint("asr_timing")
                            t_fp = [tep["base_url"], self.cfg.asr.api_timing_model.strip(), ALIGN_V]
                        else:
                            t_fp = [self.cfg.asr.api_timing_model.strip(), ALIGN_V]
                        if self.cfg.asr.align_fallback:
                            t_fp += ["fallback", self.cfg.asr.align_engine, FORCED_ALIGN_V]
                        d["api"]["timing"] = t_fp
                if kind == "gemini" and (self.cfg.project.context.strip() or self.cfg.project.synopsis.strip()):  # 背景资料也发给大模型
                    d["api"]["context"] = digest("\n\n".join(x for x in (self.cfg.project.context.strip(), self.cfg.project.synopsis.strip()) if x))
                if (kind in ("gemini", "elevenlabs") or is_or_mai) and self._user_terms():  # 术语表里人工给的名字发给大模型或词表偏置转写接口
                    d["api"]["names"] = digest([[t.get("src"), t.get("reading"), t.get("type")] for t in self._user_terms()])
            elif self.cfg.asr.segment_mode in ("sbd", "rules"):
                d["segment"] = self.cfg.asr.segment_mode
            if self.cfg.asr.api_refine or self.cfg.asr.gap_recall:
                from ..sources.asr_refine import RECALL_V, REFINE_V
                from ..sources.forced_align import FORCED_ALIGN_V

                rep = self.cfg.endpoint("asr_refine")
                ctx_s = "\n\n".join(x for x in (self.cfg.project.context.strip(), self.cfg.project.synopsis.strip()) if x)
                asr_terms = self._asr_names()
                terms_fp = digest([[t.get("src"), t.get("reading"), t.get("type")] for t in asr_terms]) if asr_terms else None
                base_ref = {
                    "base_url": rep["base_url"], "model": rep["model"],
                    **({"backend": rep["kind"]} if rep.get("kind", "openai") != "openai" else {}),
                    **({"effort": self.cfg.effort("asr_refine")} if self.cfg.effort("asr_refine") else {}),
                    **({"keep_fillers": True} if self.cfg.asr.keep_fillers else {}),
                    **({"visual": float(self.cfg.asr.api_visual_interval or 5.0)} if self.cfg.asr.api_visual else {}),
                    **({"context": digest(ctx_s)} if ctx_s else {}),
                    **({"names": terms_fp} if terms_fp else {}),
                }
                if self.cfg.asr.api_refine:
                    d["refine"] = {**base_ref, "v": REFINE_V, "align": [self.cfg.asr.align_engine, FORCED_ALIGN_V]}
                if self.cfg.asr.gap_recall:
                    d["gap_recall"] = {
                        **base_ref, "v": RECALL_V, "align": [self.cfg.asr.align_engine, FORCED_ALIGN_V],
                        "vad": bool(self.cfg.asr.gap_recall_vad),
                    }
            if self.cfg.asr.diarize != "off":
                from ..sources.diarize import DIARIZE_V

                d["diarize"] = [self.cfg.asr.diarize, DIARIZE_V]
                if self.cfg.project.series:
                    from . import voices as voices_mod

                    v_dig = voices_mod.voices_digest(config_mod.series_dir(self.cfg.project.series))
                    if v_dig:
                        d["series_voices"] = v_dig
            if self.cfg.asr.speaker_names:
                oep = self.cfg.endpoint("organize")
                ctx_s = "\n\n".join(x for x in (self.cfg.project.context.strip(), self.cfg.project.synopsis.strip()) if x)
                terms_fp = digest([[t.get("src"), t.get("reading"), t.get("tr"), t.get("type")] for t in self._user_terms()]) if self._user_terms() else None
                d["speaker_names"] = {
                    "model": oep["model"],
                    **({"context": digest(ctx_s)} if ctx_s else {}),
                    **({"names": terms_fp} if terms_fp else {}),
                }
            return d or None
        if name in VIDEO_STAGES:  # 视频文件 + 实际封装 / 压制进去的字幕内容（默认轨不是第一条时也记上）
            return {"video": file_stamp(self.proj.video), "tracks": [
                {"lang": t["lang"], "title": t["title"],
                 "sub": digest(t["path"].read_text(encoding="utf-8-sig")) if t["path"].exists() else None,
                 **({"default": True} if t.get("default") and i else {})}
                for i, t in enumerate(self._video_tracks(name, self._video_profiles))]}
        if name == "ocr_refine":
            o = self.cfg.ocr
            vep = self.cfg.endpoint("vision")
            model = vep["model"] if o.refine == "vlm" else None
            vkind = vep.get("kind", "openai") if o.refine == "vlm" else "openai"
            veffort = self.cfg.effort("vision") if self._refine_on() else ""
            if self._refine_on() and o.refine_mode == "crop":  # 本地截图方式：选项和 0.3 以前一样记进指纹
                return {"model": model, "mode": "crop",
                        **({"kind": vkind} if vkind != "openai" else {}),
                        **({"effort": veffort} if veffort else {}),
                        **({"context": True} if o.refine_context else {}),
                        **({"frame_width": o.refine_context_width} if o.refine_context and o.refine_context_width != 640 else {}),
                        **({"boxed": True} if o.refine_boxed else {}), **({"batch": o.refine_batch} if o.refine_batch != 4 else {})}
            unread = load_json(self.proj.stage("ocr_unread.json"), [])  # 本地认不出字的地方变了也要重新复核
            return {"model": model,
                    **({"kind": vkind} if vkind != "openai" else {}),
                    **({"effort": veffort} if veffort else {}),
                    **({"unread": digest(unread)} if unread and self._refine_on() else {}),
                    **({"frame_width": o.refine_frame_width}
                       if self._refine_on() and o.refine_frame_width != 1920 else {}),
                    **({"vlm_box": bool(o.refine_vlm_box)} if self._refine_on() else {}),
                    **({"scroll": o.refine_scroll} if self._refine_on() and o.refine_scroll != "single" else {}),
                    **({"lock_local": True} if self._refine_on() and o.refine_lock_local else {})}
        if name in ("organize", "translate"):
            mode = self._llm_mode()
            c = self.cfg.llm
            effort = self.cfg.effort("translate") if mode == "api" else ""
            if name == "translate":  # 翻译：分组翻、思考程度、参考画面（默认开着，关掉才记）、参考语音（默认关着，开了才记）、作品术语表
                tep = self.cfg.endpoint("translate")
                tkind = tep.get("kind", "openai") if mode == "api" else "openai"
                lep = self.cfg.endpoint("listen")
                listen_fp = f"{lep['kind']}:{lep['model']}" if lep.get("kind", "openai") != "openai" else lep["model"]
                leffort = self.cfg.effort("listen") if self._use_listen(mode) else ""
                return {"src": self.src, "mode": mode, "series": self._series_terms_digest(),
                        "model": tep["model"] if mode == "api" else None,
                        **({"kind": tkind} if tkind != "openai" else {}),
                        **({} if self._use_frames(mode) or mode != "api" else {"frames": False}),
                        **({"listen": listen_fp} if self._use_listen(mode) else {}),
                        **({"listen_effort": leffort} if leffort else {}),
                        **({"grouped": 1} if c.grouped and mode == "api" else {}),
                        **({"effort": effort} if effort else {})}
            jobs = None
            if mode == "export":  # 外部助手改了结果文件，就重新导入；导出任务时整理和翻译一起做，排版选项也算
                jobs = [file_stamp(f)["mtime"] for f in sorted((self.proj / "jobs").glob("*.result.json"))]
            oep = self.cfg.endpoint("organize")
            okind = oep.get("kind", "openai") if mode == "api" else "openai"
            oe = self.cfg.effort("organize") if mode == "api" else ""
            return {"src": self.src, "mode": mode, "series": self._series_terms_digest(), "jobs": jobs,
                    "model": oep["model"] if mode == "api" else None,
                    **({"kind": okind} if okind != "openai" else {}),
                    **({} if self._use_frames(mode) or mode != "api" else {"frames": False}),
                    **({"effort": oe} if oe else {}),
                    **({"lang_options": digest(self.cfg.render.lang_options)} if mode == "export" else {}),
                    **({"skip_sound_annotations": True} if self.cfg.subs.skip_sound_annotations else {})}
        return None

    def input_fp(self, name):
        d = DEFS[name]
        return digest({"v": d.version, "cfg": self.cfg.pick(*d.keys), "extra": self._extra(name),
                       "deps": [self.fps.get(x, {}).get("out") for x in d.deps]})

    def _pending_path(self):
        return self.proj.stage("redo_pending.json")

    def _pending(self):
        """要求重做、还没做完的步骤：{步骤: {"fresh": 不用缓存}}。中途停止的话下次运行接着重做，界面上也显示“将重做”。"""
        return load_json(self._pending_path(), {})

    def _cached(self, name, fp_in):
        rec = load_json(self._fp_path(name))
        if name in self.opts.redo or "all" in self.opts.redo or name in self._pending() or not rec or rec.get("in") != fp_in:
            return None
        if not self._out_path(name).exists():
            return None
        return rec

    def stage(self, name, fn, force=False):
        fp_in = self.input_fp(name)
        rec = None if force else self._cached(name, fp_in)
        if rec:
            self.results[name] = load_json(self._out_path(name))
            self.fps[name] = rec
            emit({"type": "stage", "name": name, "status": "cached", "seconds": rec.get("seconds")})
            return self.results[name]
        if self.cancel is not None and self.cancel.is_set():
            emit({"type": "stage", "name": name, "status": "cancelled"})
            raise Cancelled()
        emit({"type": "stage", "name": name, "status": "running"})
        t = time.time()
        outer = env.current_stage()
        env.set_stage(name)
        env.set_fresh((self._pending().get(name) or {}).get("fresh"))
        try:
            result = fn()
        except Waiting:
            emit({"type": "stage", "name": name, "status": "waiting"})
            raise
        except Cancelled:
            emit({"type": "stage", "name": name, "status": "cancelled"})
            raise
        except Exception as e:
            emit({"type": "stage", "name": name, "status": "failed", "error": str(e)})
            raise
        finally:
            self._save_stage_log(name, t)
            env.set_stage(outer)
            env.set_fresh(False)
        if self.cancel is not None and self.cancel.is_set():
            # 中途按了停止：有的地方会把取消当成一次失败接着往下做（结果不完整），不能存成“完成”，下次还要重做
            emit({"type": "stage", "name": name, "status": "cancelled"})
            raise Cancelled()
        save_json(self._out_path(name), result, compact=True)
        rec = {"in": fp_in, "out": digest(result), "seconds": round(time.time() - t, 1)}
        save_json(self._fp_path(name), rec)
        pending = self._pending()
        if pending.pop(name, None) is not None:
            save_json(self._pending_path(), pending)
        self.results[name] = result
        self.fps[name] = rec
        self.ran.append(name)
        emit({"type": "stage", "name": name, "status": "done", "seconds": rec["seconds"]})
        return result

    def _save_stage_log(self, name, t0):
        """这一步的日志存成 stages/<步骤>.log（界面上点步骤能看；程序重启后也在）。"""
        stamp = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(t0))
        lines = [f"# {stamp}  用时 {time.time() - t0:.0f}s"] + env.stage_lines()
        try:
            self.proj.stage(name + ".log").write_text("\n".join(lines) + "\n", encoding="utf-8")
        except OSError:
            pass

    def stage_log(self, name):
        p = self.proj.stage(name + ".log")
        return p.read_text(encoding="utf-8").splitlines() if p.exists() else []

    def plan(self):
        """不运行，算出每一步的状态：done 可复用 / stale 要重做 / missing 还没跑过。界面改配置前用来预演。"""
        asr = load_json(self._out_path("asr"), {"language": None})
        subs = load_json(self._out_path("subs"), [])
        self.src = self._resolve_source(asr, subs, quiet=True)
        status = {}
        pending = self._pending()
        for name in self._stage_names():
            rec = load_json(self._fp_path(name))
            if not rec or not self._out_path(name).exists():
                status[name] = "missing"
                continue
            if any(status.get(d) != "done" for d in DEFS[name].deps):
                status[name] = "stale"
                continue
            for d in DEFS[name].deps:
                self.fps[d] = load_json(self._fp_path(d))
            status[name] = "done" if rec.get("in") == self.input_fp(name) and name not in pending else "stale"
        out = []
        for n in self._stage_names():
            item = {"stage": n, "status": status[n], "seconds": (load_json(self._fp_path(n)) or {}).get("seconds")}
            off = self._off_reason(n)
            if off:  # 配置里关着：运行时这一步什么也不做（下游的“要不要重做”仍按真实状态算）
                item.update(status="off", note=off)
            elif status[n] == "done" and (empty := self._empty_note(n)):
                item.update(status="empty", note=empty)
            elif n in pending:
                item["note"] = "要求重做" + ("（不用缓存）" if pending[n].get("fresh") else "")
            out.append(item)
        return out

    def _off_reason(self, name):
        """这一步在当前配置下不会做任何事：返回说明，否则 None。"""
        c = self.cfg
        info = load_json(self._out_path("probe")) or {}
        if name == "audio" and info and not info.get("has_audio"):
            return "没有音轨"
        if name == "subs" and (not c.subs.enabled or (self.opts.subs_path or "").lower() == "none"):
            return "未启用"
        if name == "asr" and not c.asr.enabled:
            return "未启用"
        if name == "ocr" and (not c.ocr.enabled or (info and not info.get("video"))):
            return "未启用"
        if name == "ocr_refine" and (not c.ocr.enabled or c.ocr.refine != "vlm"):
            return "未启用"
        if name == "align" and not c.fusion.auto_sync:
            return "未启用"
        if name in ("organize", "translate", "annotate") and self._llm_mode() == "off":
            return "不翻译"
        return None

    def _empty_note(self, name):
        """做过了，但什么也没找到（自带字幕、画面字、语音）。"""
        r = load_json(self._out_path(name))
        if name == "subs" and r == []:
            return "没有找到字幕"
        if name == "ocr" and r == []:
            return "没有画面字"
        if name == "asr" and isinstance(r, dict) and not r.get("segments"):
            return "没有语音"
        if name == "align" and isinstance(r, dict) and not r.get("subs"):
            return "没有字幕，不用对时"
        return None

    def render_status(self, plan=None):
        """输出字幕文件这一步：done 文件都在、而且比注音结果新 / stale 要重新输出 / missing 还没输出 / off 不翻译时不输出。"""
        plan = plan or self.plan()
        ann = next((p for p in plan if p["stage"] == "annotate"), None)
        if ann and ann["status"] == "off":
            return {"status": "off", "note": "不翻译", "files": []}
        names = self.output_names()
        files = [self.proj.video.with_name(n) for n in names]
        exist = [f for f in files if f.exists()]
        if not exist:
            return {"status": "missing", "files": []}
        ann_json = self._out_path("annotate")
        fresh = ann_json.exists() and min(f.stat().st_mtime for f in exist) >= ann_json.stat().st_mtime - 1
        done = ann and ann["status"] == "done" and len(exist) == len(files) and fresh
        return {"status": "done" if done else "stale", "files": [f.name for f in exist]}

    def _stage_names(self):
        """要显示的步骤：输出视频只算配置里开着的那一种。"""
        mode = self.cfg.render.video.mode
        return [n for n in DEFS if n not in VIDEO_STAGES or n == mode]

    def load_state(self):
        """读取已有的各步结果（不运行），并推断源语言。"""
        self.results = {n: r for n in DEFS if (r := load_json(self._out_path(n))) is not None}
        for n in DEFS:
            rec = load_json(self._fp_path(n))
            if rec:
                self.fps[n] = rec
        self.src = self._resolve_source(self.results.get("asr") or {"language": None},
                                        self.results.get("subs") or [], quiet=True)
        if self.results.get("ocr_refine"):
            self.results["ocr_refine"] = self._ruby_fixed(self.results["ocr_refine"])
        return self.results

    def load_stages(self, names):
        """只读取指定步骤的结果与指纹（审校增量快路径用，跳过庞大的 ocr / align / organize 等）。"""
        self.results = {}
        self.fps = {}
        for n in names:
            r = load_json(self._out_path(n))
            if r is not None:
                self.results[n] = r
            rec = load_json(self._fp_path(n))
            if rec:
                self.fps[n] = rec
        if self.cfg.project.source == "auto":
            asr = self.results.get("asr") or load_json(self._out_path("asr")) or {"language": None}
            subs = self.results.get("subs") or load_json(self._out_path("subs")) or []
            self.src = self._resolve_source(asr, subs, quiet=True)
        else:
            self.src = self._resolve_source({"language": None}, [], quiet=True)
        if self.results.get("ocr_refine"):
            self.results["ocr_refine"] = self._ruby_fixed(self.results["ocr_refine"])
        return self.results

    def _ruby_fixed(self, events):
        """画面字找出振假名（并到下面那条画面字上，见 sources/ocr.attach_ruby）再用。存着的结果不改，每次读出来时整理。"""
        from ..sources.ocr import attach_ruby

        info = self.results.get("probe") or {}
        aspect = (info.get("video") or {}).get("aspect") or 16 / 9
        p = self._out_path("ocr_refine")
        key = None
        try:
            st = os.stat(p)
            key = (os.path.abspath(p), st.st_mtime_ns, st.st_size, self.src, aspect)
            cached = _RUBY_CACHE.get(key)
            if cached is not None:
                return cached
        except OSError:
            pass
        fixed = attach_ruby(events, lang.get(self.src), aspect)
        if key is not None:
            if len(_RUBY_CACHE) >= 16:
                _RUBY_CACHE.clear()
            _RUBY_CACHE[key] = fixed
        return fixed

    def render_context(self):
        """输出需要的东西：(字幕, 注音词, 画面比例, 硬字幕框)。先调 load_state。"""
        res = self.results
        info = res.get("probe") or {}
        aspect = (info.get("video") or {}).get("aspect") or 16 / 9
        fused = res.get("fuse")
        from ..llm.translate import shown

        ann = res.get("annotate") or {"cues": shown((res.get("translate") or {}).get("cues", [])), "tokens": {}}
        cues = ann["cues"]
        if res.get("translate") and any(c.get("manual_time") and "manual_end" not in c for c in cues):
            fresh = {
                c["id"]: c
                for c in apply_edits(shown(res["translate"]["cues"]), load_json(self.proj / "edits.json", {}), self.src)
            }
            cues = [
                dict(c, manual_start=fc.get("manual_start", False), manual_end=fc.get("manual_end", False),
                     manual_time=fc.get("manual_time", False))
                if "manual_end" not in c and (fc := fresh.get(c["id"])) is not None else c
                for c in cues
            ]
        boxes = self._hardsub_boxes(res.get("ocr_refine") or [], fused, ann.get("rects"), cues)
        self._learn_words()
        return cues, ann["tokens"], aspect, boxes

    def _learn_words(self):
        """术语表里的译名（人名、地名…）告诉译文语言的分词，折行时不把一个名字拆开（“加贺 / 市内”）。"""
        terms = ((self.results.get("translate") or {}).get("glossary") or {}).get("terms", [])
        words = [t.get("tr", "") for t in terms if isinstance(t, dict)]
        for code in {lang.canonical(t) for t in self.cfg.project.targets}:
            lang.get(code).learn_words(words)

    def reannotate_fast(self, cids, body):
        """非文本类编辑（删除 / 审校状态 / 位置对齐 / 样式微调等）的增量快路径：
        直接更新已有 annotate.json 与指纹，跳过全集 load_state、_text_rects、_tidy 和注音缓存 deepcopy。
        无法安全走快路径时返回 None，由调用方回退到完整 reannotate()。"""
        from . import rebase
        from .edits import Store

        if not cids or not isinstance(body, dict) or not body or not set(body).issubset(FAST_EDIT_FIELDS):
            return None
        if "annotate" in self.opts.redo or "all" in self.opts.redo or "annotate" in self._pending():
            return None
        self.load_stages(["probe", "fuse", "ocr_refine", "translate", "annotate"])
        translated = self.results.get("translate")
        before = self.results.get("annotate")
        if translated is None or before is None or not self.fps.get("annotate"):
            return None
        store = Store(self.proj)
        edits = store.load()
        base = rebase.base_of(translated["cues"])
        if (edits["cues"] or edits["ops"]) and edits.get("base") and edits.get("base") != base:
            return None  # 翻译结果已变，需要完整 rebase
        self._sync_edits(translated)
        old_cues = before.get("cues") or []
        old_tokens = before.get("tokens") or {}
        cid_set = set(cids)
        if body.get("delete"):
            del_ocr = {s for c in old_cues if c["id"] in cid_set for s in c.get("sources", []) if str(s).startswith("o")}
            rem_ocr = {s for c in old_cues if c["id"] not in cid_set for s in c.get("sources", []) if str(s).startswith("o")}
            if del_ocr & rem_ocr:
                return None  # 被删字幕与保留字幕共享同一画面字来源，需重算 _text_rects
            new_cues = [c for c in old_cues if c["id"] not in cid_set]
            new_tokens = {k: v for k, v in old_tokens.items() if k not in cid_set}
        else:
            existing = {c["id"] for c in old_cues}
            if any(cid not in existing for cid in cid_set):
                return None
            upd = {k: v for k, v in body.items() if k != "delete"}
            new_cues = [{**c, **upd} if c["id"] in cid_set else c for c in old_cues]
            new_tokens = dict(old_tokens)
        result = {"cues": new_cues, "tokens": new_tokens, "rects": before.get("rects") or {}}
        fp_in = self.input_fp("annotate")
        save_json(self._out_path("annotate"), result, compact=True)
        # 跳过对庞大 tokens 体的 sort_keys 哈希：快路径不改动任何保留条目的注音内容
        rec = {"in": fp_in, "out": digest({"cues": new_cues, "rects": result["rects"], "tkeys": sorted(new_tokens)}), "seconds": 0.0}
        save_json(self._fp_path("annotate"), rec)
        self.results["annotate"] = result
        self.fps["annotate"] = rec
        return before

    def reannotate(self, loaded=False):
        """只重做注音（编辑字幕、改读音词典后调用）：直接用已有的翻译结果。
        就算上游配置改过、翻译已经“过期”，也不会在这里重新识别或重新翻译（那要用户自己点运行）。
        loaded：已经调过 load_state（不用再读一遍）。"""
        if not loaded:
            self.load_state()
        translated = self.results.get("translate")
        if translated is None:
            raise RuntimeError("还没有翻译结果，先运行一次")
        self._sync_edits(translated)  # 先对好修改记录再算指纹，免得刚做完又显示“将重做”
        self.results["annotate"] = self.stage("annotate", lambda: self._annotate(translated))
        return self

    def export(self, only=None):
        """只做输出（用已有结果）：only 是方案名列表，None = 全部启用的方案。返回输出文件名。"""
        self.load_state()
        cues, tokens, aspect, boxes = self.render_context()
        return self._render(cues, tokens, aspect, boxes, only)

    def export_video(self, mode, profiles=None):
        """用已有结果输出字幕，再封装 MKV / 压制硬字幕。profiles：用哪些方案（None = 按配置）。"""
        self.load_state()
        if "annotate" not in self.results:
            raise RuntimeError("还没有字幕结果，先运行一次")
        cues, tokens, aspect, boxes = self.render_context()
        self._render(cues, tokens, aspect, boxes, profiles)
        env.set_cancel(self.cancel)
        try:
            self._video(mode, profiles)
        finally:
            env.set_cancel(None)
        return self

    def _round_stages(self):
        """这一轮运行会经过的步骤（按“运行到”截止；输出视频只在运行到最后时才做）。"""
        until = STAGES.index(self.opts.until)
        out = []
        for n in self._stage_names() + ["render"]:
            if n in VIDEO_STAGES:
                ok = self.opts.until == "render"
            else:  # 画面字复核和画面字识别一起做完才停
                ok = STAGES.index(n) <= until or (n == "ocr_refine" and self.opts.until == "ocr")
            if ok:
                out.append(n)
        return out

    def _stop(self, name):
        return STAGES.index(name) >= STAGES.index(self.opts.until)

    # ---------- 主流程 ----------
    def run(self):
        env.set_cancel(self.cancel)
        try:
            return self._run()
        finally:
            env.set_cancel(None)

    def _run(self):
        cfg, p = self.cfg, self.proj
        emit({"type": "round", "stages": self._round_stages()})  # 界面：这一轮会走到的步骤先显示成“待执行”
        log(f"=== {p.video.name}")
        log(f"工作目录：{p.root}")
        t_all = time.time()
        self._fresh_start()
        from ..sources import media

        info = self.stage("probe", lambda: media.probe(str(p.video)))
        if self._stop("probe"):
            return self._done(t_all)

        def do_audio():
            if not info.get("has_audio"):
                return {"wav": None}
            log("提取音频")
            media.extract_audio(str(p.video), str(p.media("audio.wav")))
            return {"wav": "media/audio.wav", "stamp": file_stamp(p.media("audio.wav"))["size"]}
        self.stage("audio", do_audio, force=bool(info.get("has_audio")) and not p.media("audio.wav").exists())

        subs = self.stage("subs", lambda: self._load_subs(info))
        if self._stop("subs"):
            return self._done(t_all)

        asr = self._asr_fixed(self.stage("asr", self._run_asr))
        self.src = self._resolve_source(asr, subs)
        log(f"源语言：{lang.get(self.src).name}（{self.src}）")
        if self._stop("asr"):
            return self._done(t_all)

        ocr = self.stage("ocr", lambda: self._run_ocr(info))
        refined = self.stage("ocr_refine", lambda: self._refine(ocr))
        if refined is not None:
            refined = self.results["ocr_refine"] = self._ruby_fixed(refined)
        if self._stop("ocr"):
            return self._done(t_all)

        aligned = self.stage("align", lambda: self._align(subs, asr))
        fused = self.stage("fuse", lambda: self._fuse(aligned, refined, asr, info))
        self._log_fuse(fused)
        aspect = (info.get("video") or {}).get("aspect") or 16 / 9
        boxes = self._hardsub_boxes(refined, fused)
        if cfg.render.merged_debug:
            from ..render import ass

            path = f"{p.out_base}.{self.src}-merged.ass"
            ass.write_merged(path, fused["cues"], cfg.render.styles, aspect, boxes, fallback=cfg.render.fallback_style)
            self._remember_outputs([os.path.basename(path)])
            log(f"已输出原文合并字幕：{os.path.basename(path)}")
        if self._stop("fuse"):
            return self._done(t_all)

        mode = self._llm_mode()
        if mode == "off":
            log("翻译已关闭（llm.mode = off）")
            return self._done(t_all)
        try:
            organized = self.stage("organize", lambda: self._organize(fused, mode))
        except Waiting:
            self.waiting = True
            return self._done(t_all)
        if self._stop("organize"):
            return self._done(t_all)
        translated = self.stage("translate", lambda: self._translate(organized, fused, mode))
        if self._stop("translate"):
            return self._done(t_all)

        self._sync_edits(translated)
        annotated = self.stage("annotate", lambda: self._annotate(translated))
        if self._stop("annotate"):
            return self._done(t_all)
        emit({"type": "stage", "name": "render", "status": "running"})
        t = time.time()
        try:
            self._render(annotated["cues"], annotated["tokens"], aspect,
                         self._hardsub_boxes(refined, fused, annotated.get("rects"), annotated["cues"]))
        except Exception as e:
            emit({"type": "stage", "name": "render", "status": "failed", "error": str(e)})
            raise
        emit({"type": "stage", "name": "render", "status": "done", "seconds": round(time.time() - t, 1)})
        if cfg.render.video.mode != "off":
            self._video(cfg.render.video.mode)
        return self._done(t_all)

    def _done(self, t0):
        log(f"完成，用时 {time.time() - t0:.0f}s" + (f"（重做：{', '.join(self.ran)}）" if self.ran else "（全部复用缓存）"))
        return self

    # ---------- 各步骤 ----------
    def _subs_file(self):
        """用户指定或同名的外挂字幕文件（内封字幕不算，它随视频指纹变化）。"""
        arg = self.opts.subs_path or self.cfg.subs.path
        if arg and arg.lower() == "none":
            return None
        if arg:
            return arg
        return self.external_subs()

    def written_names(self):
        """本工具在这个视频旁边写出过的文件（每次输出都记下来；改了配置以后，旧的输出也认得出来）。"""
        return load_json(self.proj / "outputs.json", {"files": []})["files"]

    def _remember_outputs(self, names):
        known = self.written_names()
        merged = known + [n for n in names if n not in known]
        if merged != known:
            save_json(self.proj / "outputs.json", {"files": merged})

    def external_subs(self):
        """同名的外挂字幕（跳过本工具自己写出的）。"""
        from ..sources import subtitle

        legacy = not (self.proj / "outputs.json").exists()  # 旧项目没有输出记录：SRT 靠旁边同名的 ASS 认
        return subtitle.find_external(str(self.proj.video), skip_names=self.output_names() + self.written_names(),
                                      legacy_srt=legacy)

    @staticmethod
    def _ttml_indices(info):
        """Return stream indexes that may contain ARIB-TTML XML."""
        indices = list(info.get("data_streams") or [])
        for sub in info.get("subtitles") or []:
            if sub.get("index") is not None:
                indices.append(sub["index"])
        return list(dict.fromkeys(indices))

    @staticmethod
    def _ttml_probe_seconds(info, index):
        # Subtitle timestamps can begin well after the first 15 minutes of a recording.
        return 0 if any(s.get("index") == index for s in info.get("subtitles") or []) else 900

    def _load_subs(self, info):
        from ..sources import media, subtitle

        c = self.cfg.subs
        ratio = c.ruby_size_ratio
        if not c.enabled or (self.opts.subs_path or "").lower() == "none":
            log("不使用字幕")
            return []
        path = self._subs_file()
        if path and c.track is None:
            cues = subtitle.load_cues(path, ratio)
            log(f"字幕：{os.path.basename(path)}，{len(cues)} 条")
            return cues
        # Some 4K recordings carry ARIB-TTML XML in a stream that ffprobe labels
        # arib_caption. Detect that payload before trying libaribcaption.
        if c.track is None and (info.get("data_streams") or (info.get("video") or {}).get("height", 0) > 1080):
            cues = self._arib_ttml(info, ratio)
            if cues:
                return cues
        tracks = [s for s in info["subtitles"] if s["codec"] in media.TEXT_SUB_CODECS]
        if c.track is not None:
            tracks = [s for s in info["subtitles"] if s["sub_index"] == c.track]
        if not tracks:
            if info["subtitles"]:
                log(f"内封字幕都是图片格式（{', '.join(s['codec'] for s in info['subtitles'])}），暂不支持，按无字幕处理")
            else:
                log("没有找到字幕")
            return []
        want = self.cfg.project.source
        tracks.sort(key=lambda s: (s["codec"] != "arib_caption",
                                   want != "auto" and lang.canonical(s["lang"]) != lang.canonical(want)))
        tr = tracks[0]
        if tr["codec"] == "arib_caption" and (info.get("video") or {}).get("height", 0) > 1080:
            log(CONVERTED_2K)
        out = self.proj.media(f"embedded_sub_{tr['sub_index']}.ass")
        media.extract_sub_stream(str(self.proj.video), tr, str(out))
        cues = subtitle.load_cues(str(out), ratio)
        log(f"字幕：内封字幕轨 #{tr['sub_index']}（{tr['codec']} {tr['lang']}），{len(cues)} 条")
        return cues

    def _ttml_bin(self, info):
        """4K 广播字幕（ARIB-TTML）的数据流导出成文件，返回路径；没有返回 None（单独导出广播字幕原样用，和 _arib_ttml 导出的是同一个文件）。"""
        from ..sources import media, subtitle

        for idx in self._ttml_indices(info):  # 先读开头一小段看是不是，是才完整导出
            probe_path = self.proj.media(f"data_{idx}.probe")
            media.dump_data_stream(str(self.proj.video), idx, str(probe_path), probe_bytes=1 << 20,
                                   max_seconds=self._ttml_probe_seconds(info, idx))
            head = probe_path.read_bytes()
            probe_path.unlink()
            if not subtitle.is_arib_ttml(head):
                continue
            log(f"发现 4K 广播字幕（ARIB-TTML，数据流 #{idx}），正在完整导出")
            bin_path = self.proj.media(f"arib_ttml_{idx}.bin")
            media.dump_data_stream(str(self.proj.video), idx, str(bin_path))
            return bin_path
        return None

    def _arib_ttml(self, info, ratio):
        from ..sources import media, subtitle

        for idx in self._ttml_indices(info):
            probe_path = self.proj.media(f"data_{idx}.probe")
            media.dump_data_stream(str(self.proj.video), idx, str(probe_path), probe_bytes=1 << 20,
                                   max_seconds=self._ttml_probe_seconds(info, idx))
            head = probe_path.read_bytes()
            probe_path.unlink()
            if not subtitle.is_arib_ttml(head):
                continue
            log(f"发现 4K 广播字幕（ARIB-TTML，数据流 #{idx}），正在完整导出")
            bin_path = self.proj.media(f"arib_ttml_{idx}.bin")
            media.dump_data_stream(str(self.proj.video), idx, str(bin_path))
            cues = subtitle.load_arib_ttml(str(bin_path), ratio)
            if cues:
                log(f"字幕：ARIB-TTML（数据流 #{idx}），{len(cues)} 条")
                return cues
        return []

    def _asr_fixed(self, asr):
        """语音段修好时间再用（音乐和台词连在一起时第一个字会停在音乐开头，见 sources/asr.repair）。"""
        if not asr or not asr.get("segments"):
            return asr
        from ..sources.asr import repair

        return dict(asr, segments=repair(asr["segments"]))

    def _separate(self):
        """这次语音识别要不要先做人声分离：on / off 照办；auto = 没有字幕时（这时语音是主要来源）。"""
        c = self.cfg.asr
        if not c.enabled or c.separate == "off":
            return False
        if c.separate in ("on", "hybrid"):
            return True
        subs = self.results["subs"] if "subs" in self.results else load_json(self._out_path("subs"), None)
        return subs is not None and len(subs) == 0

    def _separation_model(self):
        from ..sources import vocals

        return vocals.model_spec(self.cfg.asr.separate_model)["name"]

    def _vocals(self, info):
        """分离出的人声（media/vocals.wav），同一个视频同一模型只做一次。"""
        from .. import gpu
        from ..sources import vocals

        spec = vocals.model_spec(self.cfg.asr.separate_model)
        out = self.proj.media("vocals.wav")
        stamp = {"video": file_stamp(self.proj.video), "model": spec["name"]}
        if out.exists() and load_json(self.proj.media("vocals.json")) == stamp:
            log(f"人声分离：复用已分离的人声（{spec['name']}）")
            return out
        on_gpu, sec = vocals.separate(
            self.proj.video, out, info.get("duration") or 0.0, gpu=gpu.vocals_ready(),
            model_id=spec["id"], hf_endpoint=self.cfg.asr.hf_endpoint,
        )
        save_json(self.proj.media("vocals.json"), stamp)
        log(f"人声分离完成（{spec['name']}），用时 {sec:.0f}s")
        return out

    def _run_asr(self):
        c = self.cfg.asr
        wav = (self.results.get("audio") or {}).get("wav")
        if not c.enabled or not wav:
            return {"segments": [], "language": None}
        from ..sources import asr

        orig_wav_rel = wav
        separated = self._separate()
        if separated:
            wav = str(self._vocals(self.results["probe"]).relative_to(self.proj.root))
            if c.backend == "local" and c.vad_threshold > 0.15:  # 背景音乐去掉了，门槛放低也不会把音乐当成说话，能多找回小声的台词
                log(f"人声已分离：人声门槛 {c.vad_threshold} → 0.15")
                c = c.model_copy(update={"vad_threshold": 0.15})

        src = self.cfg.project.source
        whisper_lang = None if src == "auto" else lang.get(src).whisper
        info = self.results["probe"]
        junk = lang.get(src).hallucinations if src != "auto" else ()
        t = time.time()
        if c.backend == "api":  # 云端接口：没有本地模型，补识别（_fill_gaps）不做
            from ..sources import asr_api

            asr_context = "\n\n".join(x for x in (self.cfg.project.context.strip(), self.cfg.project.synopsis.strip()) if x)
            extra_kw = {}
            if c.separate == "hybrid" and separated:
                extra_kw["orig_wav"] = str(self.proj / orig_wav_rel)
            if c.api_kind == "gemini":
                if c.api_visual and info.get("video"):
                    extra_kw["video_path"] = str(self.proj.video)
                if c.api_timing_provider == "local":
                    extra_kw["local_ref"] = lambda: asr.transcribe(
                        str(self.proj / wav), c.model_dump(), whisper_lang,
                        offset=info.get("audio_offset", 0.0), duration=info["duration"],
                        fill_gaps=separated, junk=junk,
                        detect_wav=self.proj / self.results["audio"]["wav"] if separated else None,
                    )[0]
                elif c.api_timing_provider == "forced_align":
                    pass  # 本机 ONNX 强制对齐在 asr_api.transcribe 内直接运行
                elif c.api_timing_provider.strip():
                    extra_kw["timing_ep"] = self.cfg.endpoint("asr_timing")
            segs, detected = asr_api.transcribe(str(self.proj / wav),
                                                dict(c.model_dump(), context=asr_context, names=self._asr_names()),
                                                self.cfg.endpoint("asr"),
                                                whisper_lang, offset=info.get("audio_offset", 0.0),
                                                duration=info["duration"], junk=junk, cache_dir=self.proj / "llm_cache",
                                                **extra_kw)
        else:
            segs, detected = asr.transcribe(str(self.proj / wav), c.model_dump(), whisper_lang,
                                            offset=info.get("audio_offset", 0.0), duration=info["duration"],
                                            fill_gaps=separated, junk=junk,
                                            detect_wav=self.proj / self.results["audio"]["wav"] if separated else None)
            if c.segment_mode in ("sbd", "rules") and any(s.get("words") for s in segs):
                from ..sources import segment

                before_n = len(segs)
                tagged = [dict(s, timing="word") if s.get("words") and not s.get("timing") else s for s in segs]
                segs = segment.resegment_segments(tagged, language=detected or whisper_lang or "", mode=c.segment_mode, c=c.model_dump())
                if len(segs) != before_n:
                    log(f"智能断句（{'SaT-3L-SM + 文节 DP' if c.segment_mode == 'sbd' else '规则 + 文节 DP'}）：{before_n} 段 → {len(segs)} 段")
        # 只有别的（非拉丁）文字、完全没有这种语言文字的段丢掉：日语节目里冒出的“시청해주셔서 감사합니다”
        # （韩语的“谢谢观看”）是幻觉；英文歌词之类的拉丁字母不算
        pack = lang.get(lang.canonical(detected) if detected else src)
        foreign = re.compile(r"[가-힣぀-ヿ一-鿿Ѐ-ӿ؀-ۿ฀-๿]")

        def drop_foreign(items):
            return [x for x in items if pack.meaningful.search(x["text"]) or not foreign.search(x["text"])]

        kept = drop_foreign(segs)
        if len(kept) < len(segs):
            log(f"去掉 {len(segs) - len(kept)} 段不是{pack.name}的语音识别结果（多半是幻觉）")

        # 第三阶段（可选）：多模态锚点精校 + 人声能量空窗漏句召回
        if c.api_refine or c.gap_recall:
            from ..sources import asr_refine

            rep = self.cfg.endpoint("asr_refine")
            asr_ctx = "\n\n".join(x for x in (self.cfg.project.context.strip(), self.cfg.project.synopsis.strip()) if x)
            ref_cfg = dict(
                c.model_dump(),
                api_effort=self.cfg.effort("asr_refine"),
                context=asr_ctx,
                names=self._asr_names(),
            )
            ref_kw = {
                "c": ref_cfg,
                "offset": info.get("audio_offset", 0.0),
                "orig_wav": str(self.proj / orig_wav_rel) if (c.separate == "hybrid" and separated) else None,
                "video_path": str(self.proj.video) if (c.api_visual and info.get("video")) else None,
                "cache_dir": self.proj / "llm_cache",
            }
            eff_lang = detected or whisper_lang or ""
            if c.api_refine and kept:
                kept = asr_refine.refine_segments_multimodal(kept, str(self.proj / wav), rep, eff_lang, **ref_kw)
            if c.gap_recall:
                kept = asr_refine.recall_vocal_gaps(kept, str(self.proj / wav), rep, eff_lang, duration=info["duration"], **ref_kw)
            before_f = len(kept)
            kept = drop_foreign(kept)
            if len(kept) < before_f:
                log(f"去掉 {before_f - len(kept)} 段精校/召回中不是{pack.name}的异常结果")

        # 第四阶段（可选）：离线 ONNX 声纹说话人分离/跨块统一（自动匹配作品声纹库）+ 纯文本 LLM 说话人角色名归属
        if c.diarize != "off" and kept:
            from ..sources import diarize

            known_voices = None
            if self.cfg.project.series:
                from . import voices as voices_mod

                known_voices = voices_mod.load_voices(config_mod.series_dir(self.cfg.project.series)) or None
            kept = diarize.diarize_segments(
                kept, str(self.proj / wav), c=c.model_dump(), offset=info.get("audio_offset", 0.0),
                known_voices=known_voices,
            )
        if c.speaker_names and kept and any((s.get("speaker") or "").strip() for s in kept):
            if self.cfg.endpoint_ready("organize"):
                from ..llm.client import LLM
                from ..llm.speakers import attribute_speakers

                llm = LLM(self.cfg, cache_dir=self.proj / "llm_cache", effort=self.cfg.effort("organize"), purpose="organize")
                attribute_speakers(
                    llm, kept,
                    context=self.cfg.project.context,
                    synopsis=self.cfg.project.synopsis,
                    terms=self._user_terms(),
                )
            else:
                log("说话人角色归属：未配置整理/翻译大模型接口，保留声纹编号")

        log(f"语音识别完成：{len(kept)} 段，用时 {time.time() - t:.0f}s")
        return {"segments": kept, "language": detected}

    def _resolve_source(self, asr, subs, quiet=False):
        src = self.cfg.project.source
        if src != "auto":
            return lang.canonical(src)
        if asr.get("language"):
            return lang.canonical(asr["language"])
        guess = lang.detect("".join(c["text"] for c in subs[:200]))
        if guess:
            return guess
        if not quiet:
            log("无法判断源语言（没有语音也没有字幕），按日语处理；可在 [project] source 里指定")
        return "ja"

    def _run_ocr(self, info):
        c = self.cfg.ocr
        if not c.enabled or not info.get("video"):
            return []
        from ..sources import ocr

        t = time.time()
        unread = []
        events = ocr.scan(str(self.proj.video), info, c.model_dump(), str(self.proj.root), lang.get(self.src).ocr_lang,
                          unread=unread, group_static=False)
        save_json(self.proj.stage("ocr_unread.json"), unread)  # 找到位置但认不出字的地方，复核时去看
        log(f"画面字识别完成：{len(events)} 条，用时 {time.time() - t:.0f}s"
            + (f"；另有 {len(unread)} 处找到了字的位置但认不出字" if unread else ""))
        return events

    def _refine(self, events):
        from ..sources.ocr import drop_offscreen, group_static

        events = [drop_offscreen(dict(e)) for e in events]  # 老的扫描结果：移动的字框里不算移出画面的块
        v = (self.results.get("probe") or {}).get("video") or {}
        aspect = v.get("aspect") or 16 / 9
        if self.cfg.ocr.refine != "vlm" or not events:
            return group_static(events, aspect) if events else events
        o = self.cfg.ocr
        use_frames = (o.refine_mode != "crop" and bool(self.proj.video and os.path.exists(str(self.proj.video)) and v.get("width")))
        if not use_frames:
            events = group_static(events, aspect)
        from ..fusion.fuse import prefilter

        prefilter(events, self.results["probe"]["duration"], lang.get(self.src))
        ruby = {e["id"] for e in self._ruby_fixed(events) if e.get("ruby_of")}
        for e in events:  # 振假名不用送去复核（会并到下面那条上）
            if e["id"] in ruby:
                e["prefiltered"] = True
        if o.refine_mode == "crop":
            from ..llm import refine_crop

            on = self._refine_on()
            return refine_crop.refine_ocr(events, self.cfg, str(self.proj.root), self.proj / "llm_cache", video=self.proj.video,
                                          context=on and o.refine_context, frame_width=o.refine_context_width,
                                          boxed=on and o.refine_boxed, batch=o.refine_batch)
        from ..llm.refine import refine_ocr

        out = refine_ocr(events, self.cfg, str(self.proj.root), self.proj / "llm_cache", video=self.proj.video,
                         size=(v["width"], v["height"]) if v.get("width") else None,
                         unread=load_json(self.proj.stage("ocr_unread.json"), []))
        if use_frames and out and not any("text_local" in e for e in out):
            return group_static(out, aspect)  # 全为预筛台标/振假名（无须送 VLM 复核的条目）时保持静态分组
        return out

    def _refine_on(self):
        info = self.results.get("probe") or {}
        return self.cfg.ocr.refine == "vlm" and bool(info.get("video", True))

    def _align(self, subs, asr):
        from ..fusion.align import apply_offset, estimate_offset
        from ..fusion.speakers import split_speakers

        segs = asr["segments"]
        off = 0.0
        if subs and segs and self.cfg.fusion.auto_sync:
            o, gain = estimate_offset(subs, segs)
            if abs(o) >= 0.15 and gain >= 0.05:
                log(f"字幕与语音整体差 {o:+.1f} 秒，已自动对齐（匹配度提升 {gain * 100:.0f}%）")
                subs, off = apply_offset(subs, o), o
        # 一条字幕里两个人各说一句的拆成各自独立的字幕（线索看不出来的先请大模型判断）
        subs = [dict(c) for c in subs]
        if any(c.get("speaker_check") for c in subs) and self.cfg.llm_mode() == "api" and self.cfg.endpoint_ready("organize"):
            from ..llm.client import LLM
            from ..llm.speakers import judge

            judge(LLM(self.cfg, cache_dir=self.proj / "llm_cache", effort=self.cfg.effort("organize"), purpose="organize"), subs, segs)
        subs = split_speakers(subs, segs)
        n = len({c["split_from"] for c in subs if c.get("split_from")})
        if n:
            log(f"说话人：{n} 条字幕里是几个人各说各的，拆成了独立的字幕")
        return {"subs": subs, "offset": off}

    def _fuse(self, aligned, ocr_events, asr, info):
        from ..fusion.fuse import fuse

        events = [dict(e) for e in ocr_events]
        out = fuse(aligned["subs"], events, asr["segments"], self.cfg.fusion.model_dump(), lang.get(self.src),
                   info["duration"])
        out["ocr_marks"] = {
            e["id"]: {k: e[k] for k in ("dropped", "dup_of", "caption", "merged_into", "card_rect", "card_span", "card_text", "card_pieces") if e.get(k)}
            for e in events
        }
        return out

    def _log_fuse(self, fused):
        s = fused["stats"]
        kept_ocr = (f"保留 {s['ocr_kept']}" if "ocr_kept" in s
                    else f"台词 {s.get('telop', 0)}，说明 {s.get('info', 0)}")
        log(f"融合：字幕 {s['subs']} 条" + (f"（只有音乐记号的 {s['subs_music']} 条不要）" if s.get("subs_music") else "") + f"；画面字 {s['ocr_total']} 条（台标 {s['ocr_logo']}，杂讯 {s['ocr_junk']}，"
            f"实物上的字 {s['ocr_scene']}" + (f"，和实物上的字连成一框的硬字幕 {s['ocr_caption']}（只留硬字幕那几行）" if s.get("ocr_caption") else "") + (f"，没有来源作证的 {s['ocr_unverified']}" if s.get("ocr_unverified") else "") + f"，振假名 {s.get('ocr_ruby', 0)}，与字幕重复 {s['ocr_dup']}，{kept_ocr}）；"
            f"语音 {s['asr_total']} 段（无字幕覆盖 {s['asr_uncovered']}，作为参考附到字幕上 {s['asr_hint']}）")

    def _hardsub_boxes(self, ocr_events, fused, rects=None, cues=None, avoid_overrides=None):
        """真正的硬字幕框（排除台标、背景文字）加上手动避让区，渲染时用来让开位置。rects：注音时收紧了的框（_text_rects）；
        cues：当前实际存活的字幕——只避让真正生成了字幕的画面字（含手动恢复/关联的）以及与字幕重复的硬字幕（dup_of）；
        cues 为 None（融合调试阶段）时退回 fused["items"]。
        avoid_overrides：{oid: True/False}，用户手动标记的强制避让 / 强制不避让。"""
        fused = fused or {}
        if cues is None:
            keep = {it["id"] for it in fused.get("items") or [] if it["src"] in ("ocr", "telop", "info")}
        else:
            keep = {s for c in cues for s in c.get("sources", [])}
        edits = normalize_edits(load_json(self.proj / "edits.json", {}))
        if avoid_overrides is None:
            avoid_overrides = edits.get("ocr_avoid") or {}
        marks = fused.get("ocr_marks", {})
        rects = rects or {}
        cap = lambda e: (marks.get(e["id"]) or {}).get("caption") or {}
        out = []
        for e in ocr_events or []:
            oid = e["id"]
            mk = marks.get(oid) or {}
            if mk.get("merged_into") and oid not in avoid_overrides and oid not in keep:
                continue  # 已被 _group_layout_cards 并入主卡的子行：由主卡 card_rect 统一代表，不重复生成幽灵框
            r = cap(e).get("rect") or rects.get(oid) or mk.get("card_rect") or e["rect"]
            dropped = mk.get("dropped") if marks else e.get("dropped")
            if oid in avoid_overrides:
                if not avoid_overrides[oid]:
                    continue
                vert = False  # 手动强制避让时，即使是竖排框也纳入避让
            elif oid in keep or mk.get("dup_of"):
                vert = e.get("vertical")
            elif (e.get("kind") == "caption" and not e.get("vertical")
                  and not dropped and not e.get("ruby_of")
                  and r[3] >= 0.82 and (r[3] - r[1]) <= 0.28):
                # 通用规则：VLM 确认为后期叠加字（caption）且位于底部字幕带（如片尾演职员表、新闻滚动条、底部预告），
                # 即使未生成翻译字幕也自动避让；海报/招牌/杂讯（scene / None）及非底部未译字绝不纳入。
                vert = False
            else:
                continue
            span = mk.get("card_span")
            s0, s1 = (span[0], span[1]) if span else (e["start"], e["end"])
            out.append({"id": oid, "start": s0, "end": s1, "rect": r, "vertical": vert})
        for z in edits.get("avoid_zones") or []:
            out.append({"id": z["id"], "start": z["start"], "end": z["end"], "rect": z["rect"], "vertical": False, "zone": True})
        return out

    # ---------- 翻译 ----------
    def _llm_mode(self):
        return self.opts.translate or self.cfg.llm_mode()

    def glossary_path(self):
        """主术语表路径：归入作品时指向作品共享表，否则指向单集表（兼容旧调用）。"""
        name = self.cfg.project.series
        return config_mod.series_dir(name) / "glossary.json" if name else self.proj / "glossary.json"

    def series_glossary_path(self):
        name = self.cfg.project.series
        return config_mod.series_dir(name) / "glossary.json" if name else None

    def episode_glossary_path(self):
        return self.proj / "glossary.json"

    def _use_frames(self, mode):
        info = self.results.get("probe") or {}
        return bool(self.cfg.llm.frames) and mode == "api" and bool(info.get("video", True))

    def _use_listen(self, mode):
        lep = self.cfg.endpoint("listen")
        return (bool(self.cfg.llm.listen_audio) and mode == "api" and bool((self.results.get("audio") or {}).get("wav"))
                and lep.get("kind", "openai") in ("openai", "agy") and bool(lep["model"]))  # 没设听音模型就不听，指纹也不变

    def _frames(self, items):
        """每条候选字幕出现时的画面小图（取中间时刻），存在 media/frames/，再翻译时直接用。返回 {条目 id: 路径}。"""
        from ..sources import media

        mid = {it["id"]: (it["start"] + it["end"]) / 2 for it in items}
        t0 = time.time()
        got = media.grab_frames(str(self.proj.video), mid.values(), self.proj.media("frames"),
                                on_progress=lambda n, total: progress(n, total, "截取画面"))
        out = {i: got[round(t * 2) / 2] for i, t in mid.items() if round(t * 2) / 2 in got}
        log(f"翻译参考画面：{len(set(out.values()))} 张截图（用时 {time.time() - t0:.0f}s）")
        return out

    def _own_auto(self, t):
        """这一集自己整理出来、没人改过的术语：重新翻译时换成新整理的。改过的（edited）当成确认过的，留着、照它翻。"""
        return t.get("from") == self.proj.stem and not t.get("edited")

    def _series_terms(self):
        """翻译时已知的术语：作品共享术语（自动迁移旧版膨胀表） + 本集人工/确认术语（不含本集旧自动条目）。"""
        from . import glossary as gl_mod

        series_terms = gl_mod.load_series_terms(self.series_glossary_path())
        ep_terms = gl_mod.load_episode_terms(self.episode_glossary_path())
        return gl_mod.merge_tiered_terms(series_terms, ep_terms, self.proj.stem)

    def _user_terms(self):
        """术语表里人工给的（手动加的、导入的）：语音识别（多模态大模型）照这些写人名。自动整理的可能带着识别错字，不给。"""
        from . import glossary as gl_mod

        all_terms = gl_mod.load_series_terms(self.series_glossary_path()) + gl_mod.load_episode_terms(self.episode_glossary_path())
        return gl_mod.merge_terms([t for t in all_terms if t.get("from") in ("manual", "import")])

    def _asr_names(self):
        """给云端多模态 ASR 的专词表：人工术语表 + 已有广播/外挂字幕中提取的专名与高频领域词。"""
        from . import glossary as gl_mod

        out = list(self._user_terms())
        seen = {gl_mod.term_key(t.get("src")) for t in out if gl_mod.term_key(t.get("src"))}
        subs = self.results.get("subs")
        if subs is None:
            subs = load_json(self._out_path("subs"), [])
        if subs:
            from ..sources.subtitle import extract_asr_terms

            src_lang = self.cfg.project.source if self.cfg.project.source != "auto" else ""
            for t in extract_asr_terms(subs, src_lang=src_lang):
                k = gl_mod.term_key(t.get("src"))
                if k and k not in seen:
                    seen.add(k)
                    out.append(t)
        return out

    def _series_terms_digest(self):
        return digest(self._series_terms())

    def _organize(self, fused, mode):
        """整理：几路来源合并成一条条字幕（只有原文）。导出任务模式下，外部助手做的就是这一步（顺带翻好）。"""
        from ..llm import jobs, translate

        items, known = fused["items"], self._series_terms()
        if not items:
            return {"cues": [], "glossary": {"summary": "", "terms": known, "new": 0}}
        if mode == "api":
            use_grids = self._use_frames(mode) and self._ep_key("organize") not in self._no_vision_eps
            cues, glossary = translate.organize_api(
                items, self.cfg, self.proj / "llm_cache", self.src, known,
                video=self.proj.video if use_grids else None,
                grid_dir=self.proj.media("organize_grids") if use_grids else None,
                on_vision_unsupported=lambda: self._no_vision_eps.add(self._ep_key("organize")),
            )
        else:
            job_dir = self.proj / "jobs"
            cues, missing, glossary = jobs.import_jobs(job_dir, self.cfg, self.src, known)
            stamp = job_dir / "source.fp"
            fp = self.fps["fuse"]["out"]
            if self.cfg.subs.skip_sound_annotations:
                fp = f"{fp}:skip_sound_annotations"
            stale = not stamp.exists() or stamp.read_text(encoding="utf-8").strip() != fp
            if cues is None or stale:
                job_dir, n = jobs.export_jobs(items, self.cfg, job_dir, str(self.proj.video), self.src, known, fp,
                                              self.opts.config_path)
                log(f"已导出 {n} 段翻译任务：{job_dir}")
                self._hint(job_dir)
                raise Waiting()
            if missing:
                log(f"翻译任务还没完成：还差 {len(missing)} 段（{missing[0]} …）")
                self._hint(job_dir)
                raise Waiting()
            if len(self.cfg.project.targets) > 1:
                log("提示：导出任务模式目前只翻译第一个目标语言")
            log(f"已导入翻译结果：{len(cues)} 条")
        log(f"整理完成：{len(cues)} 条字幕")
        return {"cues": cues, "glossary": glossary}

    def _translate(self, organized, fused, mode):
        """翻译：把整理好的字幕翻一次（普通翻译或分组翻）、分段、统一术语和译法、其余目标语言。导出任务模式下整理时已经翻好，直接用。"""
        import copy

        from ..llm import translate

        cues, glossary = copy.deepcopy(organized["cues"]), copy.deepcopy(organized["glossary"])  # 整理的结果另存着，不改它
        if mode == "api" and cues:
            tgt_code = lang.canonical(self.cfg.project.targets[0])
            sdir = config_mod.series_dir(self.cfg.project.series) if self.cfg.project.series else None
            orig_wav_rel = (self.results.get("audio") or {}).get("wav")
            orig_wav_path = (self.proj / orig_wav_rel) if orig_wav_rel else None
            vocals_wav_path = self.proj.media("vocals.wav") if self.proj.media("vocals.wav").exists() else None
            if self.cfg.llm.song_align:
                from . import songs as songs_mod

                songs_mod.align_and_fill_songs(cues, sdir, self.cfg, self.proj / "llm_cache",
                                               orig_wav=orig_wav_path, tgt_code=tgt_code,
                                               vocals_wav=vocals_wav_path)
            locked_tr = {c["id"]: copy.deepcopy(c["tr"][tgt_code]) for c in cues
                         if c.get("song_locked") and tgt_code in (c.get("tr") or {})}
            use_frames = self._use_frames(mode) and self._ep_key("translate") not in self._no_vision_eps
            frames = self._frames(fused["items"]) if use_frames else None
            if self.cfg.llm.listen_audio and not self._use_listen(mode):
                lep = self.cfg.endpoint("listen")
                if lep.get("kind", "openai") not in ("openai", "agy"):
                    log(f"参考语音：接口「{lep['name']}」是本机 CLI（{lep['kind']}），不支持音频输入，请选择 OpenAI 兼容接口或 Antigravity CLI")
                else:
                    log("参考语音：没有设置听音模型（「设置」里给接口填“听音模型”，比如 Gemini）或者没有音频，这次不听")
            if self._use_listen(mode):
                from ..llm import listen

                listen.annotate(cues, self.cfg, self.proj / "llm_cache", self.proj / self.results["audio"]["wav"],
                                self.proj.media("listen"))
            cues, glossary = translate.translate_api(cues, glossary, fused["items"], self.cfg, self.proj / "llm_cache",
                                                     self.src, self._series_terms(), frames)
            if locked_tr:
                for c in cues:
                    if c["id"] in locked_tr:
                        c.setdefault("tr", {})[tgt_code] = locked_tr[c["id"]]
            if self.cfg.llm.song_align:
                from . import songs as songs_mod

                songs_mod.save_translated_songs(cues, sdir, tgt_code)
        # 在审校页展示之前一次性给纯语音来源条目施加温和阅读缓冲（所见即所得，审校手动微调后导出不再二次叠加）
        from ..render import layout as layout_mod

        layout_mod.apply_reading_buffer(cues)
        translate.add_quality_flags(cues)
        self._save_series_terms(glossary)
        todo = sum(1 for c in cues if c["review"] == "todo")
        log(f"翻译完成：{len(cues)} 条字幕，{todo} 条标记待审校；术语新增 {glossary.get('new', 0)} 条")
        return {"cues": cues, "glossary": glossary}

    def _save_series_terms(self, glossary):
        """把本集新发现的术语按双层策略保存：单集表始终保存；作品表仅在允许同步时回写（纪录片/单元剧不污染作品表）。"""
        from . import glossary as gl_mod

        terms = glossary.get("terms", [])
        ep_added = gl_mod.save_episode_glossary(self.episode_glossary_path(), terms, self.proj.stem)
        sp = self.series_glossary_path()
        if sp and gl_mod.should_sync_to_series(self.cfg):
            added, total = gl_mod.save_series_glossary(sp, terms, self.proj.stem)
            if added:
                log(f"作品「{self.cfg.project.series}」术语表已更新：本集新增 {added} 条，共 {total} 条")
        elif ep_added:
            log(f"单集术语表已更新：本集新增 {ep_added} 条")

    def _hint(self, job_dir):
        log("下一步：在 Claude Code 里对它说（翻译完它会自己生成最终字幕）：")
        log(f"    请按 {job_dir / 'TASK.md'} 完成翻译任务")

    # ---------- 输出 ----------
    def _profile_names(self, profile):
        targets = [lang.canonical(t) for t in self.cfg.project.targets]
        dlay = self.cfg.render.layout(profile.default_layout)
        tr = next((lang.canonical(ly.lang or targets[0]) for ly in dlay.layers if ly.role == "translation"),
                  self.src or "orig")
        return profile.filename.format(stem=self.proj.stem, tr=tr, src=self.src or "orig", ext=profile.format,
                                       name=profile.name)

    def output_names(self):
        names = []
        for prof in self.cfg.render.profiles:
            try:
                names.append(self._profile_names(prof))
            except (KeyError, IndexError):
                pass
        return names

    # ---------- 注音 ----------
    def _user_readings(self):
        """读音词典：用户全局 + 作品。{"entries": [{"lang": "ja", "src": "積丹", "reading": "しゃこたん", "proper": true}]}"""
        from .. import env

        files = [env.home() / "readings.json"]
        if self.cfg.project.series:
            files.insert(0, config_mod.series_dir(self.cfg.project.series) / "readings.json")  # 作品优先
        out = []
        for f in files:
            for e in load_json(f, {}).get("entries", []):
                out.append(dict(e, **{"from": "dict"}))
        return out

    def _readings(self, glossary):
        """优先级：读音词典 > 广播字幕官方振假名 > 画面上的振假名 > 术语表读音（源语言）；同一写法只保留优先级高的。"""
        out, seen = [], set()
        subs_list = self.results.get("subs") or load_json(self._out_path("subs"), []) or []
        sub_ruby = [{"lang": self.src, "src": h["src"], "reading": h["reading"], "proper": False, "from": "sub_ruby"}
                    for s in subs_list for h in (s.get("ruby_hints") or []) if h.get("src") and h.get("reading")]
        screen = [{"lang": self.src, "src": r["hint"]["src"], "reading": r["hint"]["reading"], "proper": False,
                   "from": "screen"}
                  for e in self.results.get("ocr_refine") or [] for r in e.get("ruby") or [] if r.get("hint")]
        terms = [{"lang": self.src, "src": t.get("src", ""), "reading": t.get("reading", ""),
                  "proper": t.get("type") in ("地名", "人名", "团体", "场所"), "from": "glossary"}
                 for t in (glossary or {}).get("terms", []) if t.get("reading") and t.get("reading") != "—"]
        for e in self._user_readings() + sub_ruby + screen + terms:
            lcode = lang.canonical(e.get("lang") or self.src)
            src, rd = e.get("src"), e.get("reading")
            k = (lcode, src)
            if src and rd and k not in seen:
                seen.add(k)
                out.append(e)
                if lcode == "ja" and (" " in src or "　" in src):
                    src_ns = re.sub(r"\s+", "", src)
                    rd_ns = re.sub(r"\s+", "", rd)
                    k_ns = (lcode, src_ns)
                    if src_ns and rd_ns and k_ns not in seen:
                        seen.add(k_ns)
                        out.append({**e, "src": src_ns, "reading": rd_ns})
        return out

    def _fresh_start(self):
        """记下这次要求重做的步骤（做完一步去掉一步，中途停止的下次接着重做）；可选这些步骤不用以前的请求缓存、
        清掉审校时的手动修改。作品的术语表不动。手动修改先备份到 backup/，清掉后撤销记录也一起清掉。"""
        import shutil

        p, redo = self.proj, self.opts.redo
        # 只记会存结果的步骤（输出视频按这一次的要求做，不记）
        asked = [n for n in self._round_stages() if n in DEFS and n not in VIDEO_STAGES and ("all" in redo or n in redo)]
        pending = self._pending()
        if asked:
            since = time.time()
            for n in asked:
                pending[n] = {"fresh": since if "no_cache" in redo else False}
            save_json(self._pending_path(), pending)
            names = "全部步骤" if "all" in redo else "、".join(STAGE_NAMES.get(n, n) for n in asked)
            log(f"要求重做：{names}" + ("（不用以前的缓存，大模型和云端语音识别重新请求）" if "no_cache" in redo else ""))
        elif pending and any(isinstance(v, dict) and v.get("fresh") for v in pending.values()):
            # 本次是普通运行 / 没勾“不用缓存”：清除之前残留的 fresh 标记，让断点续跑能复用已写入的新缓存
            for v in pending.values():
                if isinstance(v, dict) and v.get("fresh"):
                    v["fresh"] = False
            save_json(self._pending_path(), pending)
        if "clear_edits" in redo:
            files = [f for f in (p / "edits.json", p / "edits_history.json") if f.exists()]
            if files:
                stamp = time.strftime("%Y%m%d-%H%M%S")
                (p / "backup").mkdir(exist_ok=True)
                for f in files:
                    shutil.move(str(f), str(p / "backup" / f"{f.stem}-{stamp}.json"))
                log(f"已清掉审校时的手动修改（备份在 backup/edits-{stamp}.json）")

    def _sync_edits(self, translated):
        """修改记录对上这一版翻译结果（见 rebase.py）：重新翻译过就按锚点 / 内容把修改挪到新编号上；
        对不上的不套用（记进 orphans）。最后给被修改的条目记好锚点。返回整理后的修改记录。"""
        from . import rebase
        from .edits import Store

        store = Store(self.proj)
        e = store.load()
        cues = translated["cues"]
        base = rebase.base_of(cues)
        if not (e["cues"] or e["ops"]) or e.get("base") == base:
            pass
        else:
            # 旧版本的修改没有 base：修改比翻译结果新，说明是对着这一版改的，编号是对的；否则当成重新翻译过
            edited, translated_at = self.proj / "edits.json", self._out_path("translate")
            stale = bool(e.get("base")) or (translated_at.exists() and edited.exists()
                                             and translated_at.stat().st_mtime > edited.stat().st_mtime)
            if stale:
                e, moved, lost = rebase.rebase(e, cues)
                store.map_history(lambda x: rebase.rebase(x, cues)[0])
                log(f"重新翻译后：{moved} 处手动修改对到了新的字幕上" + (f"，{len(lost)} 处对不上、没有套用（审校页里能看到）" if lost else ""))
        by_id = {c["id"]: c for c in cues}
        anchors = {b: rebase.anchor(by_id[b]) for b in rebase.referenced(e) if b in by_id}
        e = {**e, "base": base, "anchors": anchors}
        if not anchors:
            e.pop("anchors")
        if e != store.load():
            store.write_quiet(e)
        return e

    def _annotate(self, translated):
        from ..llm.translate import shown

        edits = load_json(self.proj / "edits.json", {})  # 已经由 _sync_edits 对好了这一版翻译结果
        cues = apply_edits(shown(translated["cues"]), edits, self.src)
        edits = normalize_edits(edits)["cues"]
        rects = self._text_rects(cues)
        cues = self._tidy(cues, edits, rects)
        readings = self._readings(translated.get("glossary"))
        warned = set()
        mine_by = {}  # 每种语言用的读音词典 + 它的指纹（缓存的键）

        def _merge_cue_readings(base_mine, extra):
            """优先级：人工读音词典(dict) > 广播官方振假名(sub_ruby) > 本条语音听出读音(audio) > 画面振假名(screen) > 术语表(glossary)。"""
            if not extra:
                return base_mine
            high = [r for r in base_mine if r.get("from") in ("dict", "sub_ruby")]
            rest = [r for r in base_mine if r.get("from") not in ("dict", "sub_ruby")]
            audio = [{"lang": self.src, "src": r["src"], "reading": r["reading"], "proper": False, "from": "audio"}
                     for r in extra if r.get("src") and r.get("reading")]
            out, seen = [], set()
            for r in high + audio + rest:
                if r["src"] not in seen:
                    seen.add(r["src"])
                    out.append(r)
            return out

        def ann(code, text, extra_readings=None):
            pack = lang.get(code)
            if not pack.annotations and not pack.translit_name:
                return None
            if pack.code not in mine_by:
                mine = [r for r in readings if lang.canonical(r.get("lang") or self.src) == pack.code]
                mine_by[pack.code] = (mine, digest(mine))
            mine, sig = mine_by[pack.code]
            if extra_readings:
                mine = _merge_cue_readings(mine, extra_readings)
                sig = f"{sig}:{digest(extra_readings)}"
            # 审校时每改一处都要重做整集的注音：没改的字幕文字一样，结果也一样，记住上次的（分词学了新词就作废）
            key = (pack.code, getattr(pack, "generation", 0), sig, text)
            if key in _ANN_CACHE:
                return copy.deepcopy(_ANN_CACHE[key])
            try:
                words = pack.annotate(text.replace("｜", ""), mine)
                if len(_ANN_CACHE) > 50000:
                    _ANN_CACHE.clear()
                _ANN_CACHE[key] = copy.deepcopy(words)
                return words
            except ImportError as e:
                if code not in warned:
                    warned.add(code)
                    log(f"提示：{pack.name}注音需要额外依赖（{e.name}），请安装 nyasub[lang]；本次不注音")
                return None

        tokens, n_guess = {}, 0
        for c in cues:
            cue_audio_readings = (c.get("listen") or {}).get("readings") or None
            t = {"orig": ann(self.src, c["orig"]["text"], extra_readings=cue_audio_readings), "tr": {}}
            for code, v in c.get("tr", {}).items():
                w = ann(code, v["text"])
                if w is not None:
                    t["tr"][code] = w
            tokens[c["id"]] = t
            if t["orig"] and any(w["guess"] for w in t["orig"]):
                c["flags"] = list(c.get("flags", [])) + ["reading_guess"]
                if "review" not in edits.get(c["id"], {}):  # 用户手动标过的审校状态优先
                    c["review"] = "todo"
                n_guess += 1
        if any(tokens.values()):
            log(f"注音完成：{len(cues)} 条；读音词典 / 术语表 {len(readings)} 条；{n_guess} 条有读音待确认的专有名词")
        return {"cues": cues, "tokens": tokens, "rects": rects}

    def _card_events(self):
        """读取 ocr_refine 事件并叠加 _group_layout_cards 合并后的卡片几何、完整文字与全量子块 pieces。"""
        fused = self.results.get("fuse") or load_json(self._out_path("fuse"), {}) or {}
        ocr_marks = fused.get("ocr_marks") or {}
        events = {}
        for raw_e in self.results.get("ocr_refine") or []:
            oid = raw_e["id"]
            mk = ocr_marks.get(oid) or {}
            if mk.get("card_rect"):
                e = dict(raw_e, rect=mk["card_rect"], text=mk.get("card_text") or raw_e["text"])
                if mk.get("card_span"):
                    e["start"], e["end"] = mk["card_span"][0], mk["card_span"][1]
                if mk.get("card_pieces"):
                    e["pieces"] = mk["card_pieces"]
                events[oid] = e
            else:
                events[oid] = raw_e
        return events

    def _items(self, cues):
        """融合结果里的条目 {id: 条目}，加上手动恢复成字幕的画面字（被丢弃了，不在融合结果里）。"""
        fused = self.results.get("fuse") or load_json(self._out_path("fuse"), {}) or {}
        items = {i["id"]: i for i in fused.get("items", [])}
        events = self._card_events()
        for c in cues:
            for s in c.get("sources", []):
                if s not in items and s in events:
                    e = events[s]
                    items[s] = {"id": s, "src": "ocr",
                                "start": e["start"], "end": e["end"], "text": e["text"], "zone": e.get("zone"),
                                "rect": e["rect"], "ocr_score": e.get("score", 1.0),
                                **({"moving": True} if e.get("moving") else {}),
                                **({"scroll": e["scroll"]} if e.get("scroll") else {}),
                                **({"crop": e["crop"]} if e.get("crop") else {})}
        # 在时间轴上手动关联的字幕 / 语音（融合时没用上，不在融合结果里）
        extra = {s["id"]: dict(s, src="subs") for s in (self.results.get("align") or {}).get("subs", self.results.get("subs") or [])}
        extra.update({s["id"]: {"id": s["id"], "src": "asr", "start": s["start"], "end": s["end"], "text": s["text"]}
                      for s in (self._asr_fixed(self.results.get("asr")) or {}).get("segments", [])})
        for c in cues:
            for s in c.get("sources", []):
                if s not in items and s in extra:
                    items[s] = extra[s]
        return items

    def _text_rects(self, cues):
        """画面字的框只算最终原文里有的那几块字：扫描或同生同灭合并时旁边杂字被并进同一条画面字、下游又清理掉了，
        按全量子块 pieces 自动收紧（同块附属小字/注音由 tight_rect._same_block 按纯几何版面关系保留，零语种硬编码）。"""
        from ..llm.translate import covered

        events = self._card_events()
        kinds = {k for k, i in self._items(cues).items() if i["src"] in ("ocr", "telop", "info")}
        final = {}
        for c in cues:
            for s in c.get("sources", []):
                if s in kinds and s in events:
                    final[s] = final.get(s, "") + "\n" + c["orig"]["text"]
        # 原文把这条画面字的字全用上了的，框本来就对，不用看
        need = [events[i] for i, t in final.items() if not events[i].get("moving") and covered(events[i]["text"], t) < 0.95]
        pieces = {e["id"]: e["pieces"] for e in need if "pieces" in e}
        old = [e for e in need if "pieces" not in e]
        if old and (self.results.get("probe") or {}).get("video", True):
            from ..sources import ocr

            try:
                pieces.update(ocr.find_pieces(str(self.proj.video), old, self.cfg.ocr.model_dump(), lang.get(self.src).ocr_lang,
                                              self.proj.media("ocr_pieces.json")))
            except Exception as e:  # 缺识别组件、截不出画面：照旧用整个框
                log(f"重新量画面字的位置失败，照旧用整个框：{e}")
        from ..sources.ocr import tight_rect

        area = lambda r: (r[2] - r[0]) * (r[3] - r[1])
        out = {}
        for i, ps in pieces.items():
            r = tight_rect(ps, events[i]["text"], final[i])
            if r and area(r) < 0.9 * area(events[i]["rect"]):
                out[i] = r
        return out

    def _tidy(self, cues, edits, rects=None):
        """去掉不要的符号（➡ 等）；整理“｜”分段：
        - 原文和译文段数对不上（大模型拿它当换行用）、或者本来就是一屏（只有一条来源）的，去掉“｜”，排版时按长度自己断；
          手动改过文字的条目不动。
        - 落在同一条字幕中间的“｜”（大模型把字幕里的换行当成了分屏）合回去；
        - 其余的每段按来源字幕算时间（parts）。"""
        from ..textutil import overlap
        from . import segments

        marks = [m for m in self.cfg.render.strip_marks if m]
        items = {k: dict(i, rect=rects[k]) if k in (rects or {}) else i for k, i in self._items(cues).items()}
        speech = (self.results.get("asr") or {}).get("segments") or []  # 语音识别（逐字时间，给分段定时间用）
        # 融合时当成“和字幕重复”去掉的画面字：画面上打着和字幕同一句话。{字幕 id: [(开始, 结束, 画面字)]}
        events = self._card_events()
        dup_on = {}
        for oid, m in ((self.results.get("fuse") or {}).get("ocr_marks") or {}).items():
            for sid in (m.get("dup_of") or []) if oid in events else []:
                dup_on.setdefault(sid, []).append((events[oid]["start"], events[oid]["end"], events[oid]["text"]))

        def clean(t):
            for m in marks:
                t = t.replace(m, "")
            # “ / ”是给大模型看的换行标记（提示词里把来源的换行写成“ / ”），大模型有时照抄进结果，
            # 或者自己用全角“／”把一条字幕的两行（两个人说的话、标签的两行）接起来：都换回换行。数字之间的“／”（1／2）不动。
            # “‖”（提示词里的换人标记）照抄进来的也换回换行；大模型把换行符多转义了一层、写成字面“\n”的也换回换行
            t = re.sub(r" / |\s*‖\s*|\s*(?<!\d)／(?!\d)\s*|\s*\\[nN]\s*", "\n", t)
            return "\n".join(l.rstrip() for l in t.split("\n")).strip()

        from ..llm.translate import covered, fix_type, info_geometry, merge_dup_info

        cues = merge_dup_info([dict(c) for c in cues], keep=set(edits))  # 同一块画面字识别成两条的合成一条
        out = []
        for c in cues:
            orig = c["orig"]["text"]
            trs = {k: v.get("text", "") for k, v in (c.get("tr") or {}).items()}
            if not segments.bars_ok(c):  # 原文用“ / ”分段、译文用“｜”分段，段数一样：“ / ”就是分段
                orig = segments.reconcile(orig, trs) or orig
            c = dict(c, orig=dict(c["orig"], text=clean(orig)),
                     tr={k: dict(v, text=clean(v.get("text", ""))) for k, v in (c.get("tr") or {}).items()})
            c.pop("parts", None)
            c.pop("parts_onscreen", None)
            mine = edits.get(c["id"], {})
            if "type" not in mine:  # 没有画面字来源的“说明”其实是旁白（手动改过类型的不动）
                c["type"] = fix_type(c.get("type"), [items[s] for s in c.get("sources", []) if s in items])
            if c.get("type") in ("info", "name", "title") and mine.get("rect") is None:  # 手动选过位置的不动（None = 改回自动）
                # 说明类的位置按主要那条画面字算（旧结果里可能并上了画面另一处误认的字）；手动调过时间的不动时间
                srcs = [items[s] for s in c.get("sources", []) if s in items]
                geo = info_geometry(srcs)
                if geo:
                    c["rect"] = geo["rect"]
                    if srcs and all(s["src"] in ("ocr", "telop", "info") for s in srcs) and "start" not in mine and "end" not in mine:
                        c["start"], c["end"] = geo["start"], geo["end"]
            scroll_srcs = [items[s]["scroll"] for s in c.get("sources", []) if s in items and isinstance(items[s].get("scroll"), dict)]
            if scroll_srcs:
                c["scroll"] = scroll_srcs[0]
            else:
                c.pop("scroll", None)
            touched = "orig" in edits.get(c["id"], {}) or "tr" in edits.get(c["id"], {})
            # 一屏放不下的长句（两行装不下）：大模型分好的段要保留，每段单独一屏、各有时间（见 llm/translate.split_long）
            long = any(segments.screen_lines(segments.unbar(v["text"], k), k, self.cfg) > 2 for k, v in c["tr"].items())
            if "｜" in c["orig"]["text"] + "".join(v["text"] for v in c["tr"].values()) and not touched and (
                    not segments.bars_ok(c) or (segments.single_event(c, items) and not long)):
                # 一屏放得下的（大模型拿“｜”当换行用）：都不分；分段对不上的长句：保留译文的“｜”当换屏的位置，
                # 原文按比例跟着切（比按行数硬切、断在半句中间好）
                c["orig"]["text"] = segments.unbar(c["orig"]["text"], c["orig"]["lang"])
                if not long:
                    for k, v in c["tr"].items():
                        v["text"] = segments.unbar(v["text"], k)
            if segments.bars_ok(c) and not touched and c.get("type") in ("dialogue", "monologue", "narration"):
                # 大模型把一条字幕里的换行也当成了分屏（“藩は｜餌場である…”）：合回一屏；合起来两行放不下的不合。
                # 片尾职员表这种一行一项的不合
                for k in reversed(segments.card_bars(c, items)):
                    # 一条字幕里两个人各说一句：换行隔开。字幕带着说话人线索就看线索；
                    # 没有线索才按标点猜（前一段是一整句才当成换了人）
                    who = segments.voice_change(c, items, k)
                    head = segments.pieces(c["orig"]["text"])[k - 1].strip()
                    sep = "\n" if (who if who is not None else head[-1] in "。！？!?") else None
                    # 译文合哪个分界按长度比例挑（译文可能和原文错开一段，不一定是同一个）
                    at = {code: segments.match_bar(c["orig"]["text"], k, v["text"]) for code, v in c["tr"].items() if v["text"]}
                    trs = {code: segments.join_at(c["tr"][code]["text"], j, code, sep) for code, j in at.items()}
                    if any(segments.screen_lines(segments.pieces(t)[at[code] - 1], code, self.cfg) > 2
                           for code, t in trs.items()):
                        continue
                    c["orig"]["text"] = segments.join_at(c["orig"]["text"], k, c["orig"]["lang"], sep)
                    for code, t in trs.items():
                        c["tr"][code]["text"] = t
            if touched and "orig" not in mine and "｜" in c["orig"]["text"] and not segments.bars_ok(c):
                # 只改了译文：译文是对着整理过的样子改的，原文却还是大模型的原样（上面两步不动改过的条目），
                # 段数对不上就整段都不分了（“纸之城｜在富士市…”的“｜”露在字里）。原文照没改过时一样整理：
                # 落在同一条字幕中间的“｜”合回去，直到和译文段数一样；译文只有一段的，原文也不分
                want = {len(segments.pieces(v["text"])) for v in c["tr"].values() if v["text"]}
                orig = c["orig"]["text"]
                for k in reversed(segments.card_bars(c, items)):
                    if len(segments.pieces(orig)) in want:
                        break
                    who = segments.voice_change(c, items, k)
                    head = segments.pieces(orig)[k - 1].strip()
                    orig = segments.join_at(orig, k, c["orig"]["lang"], "\n" if (who if who is not None else head[-1:] in ("。", "！", "？", "!", "?")) else None)
                if want == {1}:
                    orig = segments.unbar(orig, c["orig"]["lang"])
                if len(segments.pieces(orig)) in want or want == {1}:
                    c["orig"]["text"] = orig
            n_pieces = len(segments.pieces(c["orig"]["text"]))
            for key in ("parts_type", "parts_show"):  # 每段单独的设置：段数变了就不再适用
                if c.get(key) is not None and (len(c[key]) != n_pieces or n_pieces < 2):
                    c.pop(key)
            if segments.bars_ok(c):
                mine = edits.get(c["id"], {}).get("parts")  # 手动调过每段的时间
                c["parts"] = ((mine if segments.valid_parts(mine, c) else None)
                              # 一条字幕（或画面字）拆成的几段：来源里没有分界，用语音识别的逐字时间找每段开口的时刻
                              or (segments.speech_parts(c, speech) if segments.single_event(c, items) else None)
                              or segments.part_times(c, items) or segments.proportional(c))
            # 画面上已经有原文的（硬字幕）：按段判断，只有那一段的字确实是画面字才不再显示原文；
            # 半句画面字、半句字幕的，字幕那部分的原文照常显示
            screen = [items[s]["text"] for s in c.get("sources", []) if s in items and items[s]["src"] in ("ocr", "telop", "info")]
            if screen:
                ps = segments.pieces(c["orig"]["text"]) if c.get("parts") else [c["orig"]["text"]]
                shown = [covered(p, "\n".join(screen)) >= 0.8 for p in ps]
                c["onscreen"] = all(shown)
                if c.get("parts"):
                    c["parts_onscreen"] = shown
            # 字幕的这句话画面上也打着（那条画面字当成重复去掉了）：那段时间原文已经在画面上，不再显示。
            # 两边的字得大多对得上：画面上只打了句子里提到的地名、小标题（“片野鴨池”“鮭とば”）不算
            dups = [d for s in c.get("sources", []) for d in dup_on.get(s, ())]
            if dups and not screen:
                ps = segments.pieces(c["orig"]["text"]) if c.get("parts") else [c["orig"]["text"]]
                spans = c.get("parts") or [[c["start"], c["end"]]]

                def on(p, a, b):
                    hit = [(x, y, t) for x, y, t in dups if overlap(a, b, x, y) > 0 and covered(t, p) >= 0.75]
                    cov = min(1.0, sum(overlap(a, b, x, y) for x, y, _ in hit) / max(1e-6, b - a))
                    return cov >= 0.6 and covered(p, "\n".join(t for _, _, t in hit)) >= 0.7
                shown = [on(p, a, b) for p, (a, b) in zip(ps, spans)]
                c["onscreen"] = all(shown)
                if c.get("parts"):
                    c["parts_onscreen"] = shown
            out.append(c)
        return out

    def _arib_gaiji(self):
        """若本集 4K ARIB-TTML 有无法转成标准 Unicode 的 SVG 外字，生成/复用 arib_glyphs.ttf 并返回 (ttf路径, 未映射码位集合)。"""
        from ..sources import subtitle

        bins = sorted(self.proj.root.glob("media/arib_ttml_*.bin"))
        if not bins:
            return None, set()
        glyphs = subtitle.extract_arib_ttml_glyphs(bins[0])
        if not glyphs:
            return None, set()
        svg_map = subtitle.resolve_arib_svg_map(glyphs)
        unmapped = {cp for cp in glyphs if cp not in svg_map}
        if not unmapped:
            return None, set()
        ttf_path = self.proj.media("arib_glyphs.ttf")
        if not ttf_path.exists() or ttf_path.stat().st_mtime < bins[0].stat().st_mtime:
            data = subtitle.build_arib_gaiji_ttf(glyphs)
            if not data:
                return None, set()
            ttf_path.parent.mkdir(parents=True, exist_ok=True)
            ttf_path.write_bytes(data)
        return ttf_path, unmapped

    def _render(self, cues, tokens, aspect, boxes, only=None):
        from ..render import ass, layout, srt

        self._learn_words()
        _, gaiji_cps = self._arib_gaiji()
        targets = {lang.canonical(t) for t in self.cfg.project.targets}
        seen = set()
        written = []
        for prof in self.cfg.render.profiles:
            if (only is None and not prof.enabled) or (only is not None and prof.name not in only):
                continue
            missing = {lang.canonical(ly.lang) for lcfg in self.cfg.render.used_layouts(prof) for ly in lcfg.layers
                       if ly.role == "translation" and ly.lang and ly.show != "off"} - targets
            if missing:
                log(f"提示：方案「{prof.name}」用到了 {', '.join(sorted(missing))}，但 [project] targets 里没有，这些图层会是空的")
            name = self._profile_names(prof)
            if name in seen:
                name = name.rsplit(".", 1)[0] + f".{prof.name}.{prof.format}"
            seen.add(name)
            ocr_rects = {b["id"]: b for b in boxes if b.get("id")}
            items = layout.build(cues, prof, self.cfg, self.src, tokens, ocr_rects=ocr_rects)
            path = self.proj.video.with_name(name)
            if prof.format == "ass":
                ass.write(str(path), items, prof, self.cfg.render.styles, aspect, boxes,
                          fallback=self.cfg.render.fallback_style, gaiji=gaiji_cps or None)
            else:
                srt.write(str(path), items)
            log(f"已输出「{prof.name}」：{name}")
            written.append(name)
            self.written.append((prof, name))
        bc = self._write_broadcast()
        if bc:
            written.append(bc)
        self._remember_outputs(written)
        return written

    # ---------- 广播字幕原样 ----------
    def broadcast_name(self):
        from ..render.broadcast import SUFFIX

        return f"{self.proj.stem}.{self.src or 'ja'}{SUFFIX}"

    def _broadcast_source(self, info=None, guess=False):
        """字幕是从哪种广播字幕读的（和 _load_subs 挑的一样）：("ttml", 数据文件) / ("arib", 字幕轨) / None（外挂字幕等）。

        guess：还没读字幕时也预先判断（界面用）。4K 广播字幕要先看过数据流（peek_ttml）：看过而且是的话返回 ("ttml", None)，
        还没看过返回 ("peek", None)。"""
        from ..sources import media

        c = self.cfg.subs
        info = info or self.results.get("probe") or {}
        if not c.enabled or (self.opts.subs_path or "").lower() == "none" or (self._subs_file() and c.track is None):
            return None
        bins = sorted(self.proj.root.glob("media/arib_ttml_*.bin"))
        if bins and c.track is None:
            return ("ttml", bins[0])
        if guess and c.track is None and self._ttml_indices(info) and "subs" not in self.results:
            rec = self.peeked_ttml()
            if rec is None:
                return ("peek", None)
            if rec.get("ttml") is not None:
                return ("ttml", None)
        tracks = [s for s in info.get("subtitles", []) if s["codec"] in media.TEXT_SUB_CODECS]
        if c.track is not None:
            tracks = [s for s in info.get("subtitles", []) if s["sub_index"] == c.track]
        if tracks:
            want = self.cfg.project.source
            tracks.sort(key=lambda s: (s["codec"] != "arib_caption",
                                       want != "auto" and lang.canonical(s["lang"]) != lang.canonical(want)))
            return ("arib", tracks[0]) if tracks[0]["codec"] == "arib_caption" else None
        return None

    def _peek_key(self):
        st = self.proj.video.stat()
        return f"{st.st_size}:{int(st.st_mtime)}"

    def peeked_ttml(self):
        """之前看过数据流的结果 {"ttml": 数据流序号或 None}；没看过、视频换过返回 None。"""
        rec = load_json(self.proj.media("broadcast_peek.json"))
        return rec if rec and rec.get("key") == self._peek_key() else None

    def peek_ttml(self, info):
        """读各数据流开头一小段，看有没有 4K 广播字幕（ARIB-TTML），记下来。还没运行就能知道有没有“广播字幕原样”。"""
        from ..sources import media, subtitle

        found = None
        for idx in self._ttml_indices(info):
            try:
                kwargs = {}
                if self._ttml_probe_seconds(info, idx) == 0:
                    kwargs["max_seconds"] = 0
                if media.peek_data_stream(str(self.proj.video), idx, subtitle.is_arib_ttml, **kwargs):
                    found = idx
                    break
            except Exception as e:
                log(f"检查数据流 #{idx} 失败：{e}")
        save_json(self.proj.media("broadcast_peek.json"), {"key": self._peek_key(), "ttml": found})
        return found

    def export_broadcast(self):
        """只输出广播字幕原样，不用先跑完整个流程：没探测过就先探测，4K 的字幕数据流还没导出就先导出。返回文件名。"""
        from ..sources import media

        self.load_state()
        info = self.results.get("probe") or self.stage("probe", lambda: media.probe(str(self.proj.video)))
        guess = self._broadcast_source(info, guess=True)
        if guess and guess[0] in ("peek", "ttml") and guess[1] is None:
            self._ttml_bin(info)
        if not self._broadcast_source(info):
            raise RuntimeError("这个视频没有电视广播字幕（或者「处理 › 字幕」里没用视频里的字幕）")
        if "align" not in self.results:
            log("还没做字幕对时：时间照字幕数据原样（4K 广播字幕和画面常差 1 秒左右，跑过「字幕对时」再导出会挪好）")
        name = self._write_broadcast(force=True)
        if not name:
            raise RuntimeError("广播字幕原样没有输出，原因见日志")
        self._remember_outputs([name])
        return name

    def _write_broadcast(self, force=False):
        """字幕来自广播时，另外输出一份原样的原文 ASS（render/broadcast.py）。返回文件名，没有返回 None。
        force：单独导出（不看“输出广播字幕原样”开没开）。"""
        from ..render import broadcast
        from ..sources import media

        if not self.cfg.render.broadcast and not force:
            return None
        src = self._broadcast_source()
        if not src:
            return None
        name = self.broadcast_name()
        out = self.proj.video.with_name(name)
        offset = float((self.results.get("align") or {}).get("offset") or 0.0)
        font = broadcast.pick_font(self.cfg.render.broadcast_font)
        try:
            if src[0] == "ttml":
                n = broadcast.ttml_to_ass(str(src[1]), str(out), offset, font)
            else:
                if ((self.results.get("probe") or {}).get("video") or {}).get("height", 0) > 1080:
                    log(CONVERTED_2K)
                styled = self.proj.media(f"embedded_sub_{src[1]['sub_index']}_styled.{_slug(font)}.ass")
                if not styled.exists():
                    media.extract_arib_styled(str(self.proj.video), src[1], str(styled), font)
                elif self.proj.video.exists():
                    from ..sources import arib_drcs

                    arib_drcs.patch_ass_drcs(str(self.proj.video), src[1], str(styled),
                                             skip_offset=src[1].get("skip_offset") or 0.0)
                n = broadcast.shift_ass(str(styled), str(out), offset)
        except Exception as e:  # 不影响别的输出
            log(f"广播字幕原样没有输出：{e}")
            return None
        log(f"已输出广播字幕原样：{name}（{n} 条，字体 {font}" + (f"，时间挪了 {offset:+.1f} 秒" if offset else "") + "）")
        return name

    # ---------- 输出视频 ----------
    def video_names(self):
        from ..render.video import BURN_SUFFIX, MUX_SUFFIX

        return {"mux": self.proj.stem + MUX_SUFFIX, "burn": self.proj.stem + BURN_SUFFIX}

    def _track(self, prof, name):
        targets = [lang.canonical(t) for t in self.cfg.project.targets] or [self.src]
        codes = []
        dlay = self.cfg.render.layout(prof.default_layout)
        for ly in dlay.layers:
            if ly.show == "off" or ly.role == "transliteration":
                continue
            c = lang.canonical(ly.lang or targets[0]) if ly.role == "translation" else self.src
            if c and c not in codes:
                codes.append(c)
        return {"path": self.proj.video.with_name(name), "lang": codes[0] if codes else self.src,
                "title": " / ".join(lang.get(c).name for c in codes) or prof.name, "profile": prof.name}

    def _broadcast_track(self):
        path = self.proj.video.with_name(self.broadcast_name())
        if not (self.cfg.render.broadcast and path.exists() and self._broadcast_source()):
            return None
        return {"path": path, "lang": self.src, "title": f"{lang.get(self.src).name}（广播字幕原样）", "profile": "broadcast"}

    def _video_tracks(self, mode, profiles=None):
        """要封装 / 压制的字幕：这次输出的（没输出过就按配置推算文件名）里，按指定方案挑。
        封装：选中的方案 + 广播字幕原样（有、而且开着的话）。
        压制：只压一条——指定了方案（界面上某个方案的按钮、或者 render.video.burn）就压那个，ASS / SRT 都行，
        "broadcast" 是广播字幕原样；没指定就压第一个 ASS 方案。"""
        vc = self.cfg.render.video
        if mode == "burn" and not profiles and vc.burn:
            profiles = [vc.burn]
        if mode == "burn" and profiles and profiles[0] == "broadcast":
            bc = self._broadcast_track()
            if not bc:
                raise RuntimeError("没有广播字幕原样（字幕不是来自广播，或者输出方案里关掉了）")
            return [bc]
        want = profiles or vc.profiles
        written = self.written or [(p, self._profile_names(p)) for p in self.cfg.render.profiles if p.enabled]
        picked = [(p, n) for p, n in written if not want or p.name in want]
        if mode == "burn":
            if profiles:  # 指定的方案按指定的顺序
                picked = sorted(picked, key=lambda x: profiles.index(x[0].name))[:1]
            else:
                picked = [(p, n) for p, n in picked if p.format == "ass"][:1]
        tracks = [self._track(p, n) for p, n in picked]
        if mode == "mux" and ("broadcast" in want if want else vc.broadcast) and (bc := self._broadcast_track()):
            tracks.append(bc)
        if mode == "mux" and tracks:  # 默认字幕轨：指定的那条（不在封装的字幕里就是第一条）
            k = next((i for i, t in enumerate(tracks) if t["profile"] == vc.default), 0)
            tracks[k]["default"] = True
        dup = [sum(x["title"] == t["title"] for x in tracks) > 1 for t in tracks]
        for t, d in zip(tracks, dup):  # 名字重复时（比如同一种语言的 ASS 和 SRT）加上方案名
            if d:
                t["title"] += f"（{t['profile']}）"
        return tracks

    def _srt_for_burn(self, track):
        """压制 SRT 方案：用这个方案第一个显示的图层的样式，转成 ASS 再压（SRT 本身没有字体、字号）。"""
        from ..render import ass

        prof = next((p for p in self.cfg.render.profiles if p.name == track["profile"]), None)
        dlay = self.cfg.render.layout(prof.default_layout) if prof else None
        ly = next((l for l in (dlay.layers if dlay else []) if l.show != "off"), None)
        style = self.cfg.render.style(ly.style if ly else self.cfg.render.fallback_style)
        aspect = ((self.results.get("probe") or {}).get("video") or {}).get("aspect") or 16 / 9
        return ass.from_srt(track["path"], self.proj.media("burn_srt.ass"), style, aspect)

    def _video(self, mode, profiles=None):
        from ..render import video

        vc = self.cfg.render.video
        self._video_profiles = profiles
        tracks = self._video_tracks(mode, profiles)
        if not tracks:
            raise RuntimeError("没有可用的字幕方案" + ("（压制硬字幕需要 ASS 方案）" if mode == "burn" else ""))
        out = self.proj.video.with_name(self.video_names()[mode])
        info = self.results.get("probe") or {}
        vinfo, duration = info.get("video"), info.get("duration") or 0.0

        def do():
            from ..sources.media import _need

            _need("ffmpeg")
            if mode == "burn" and str(tracks[0]["path"]).lower().endswith(".srt"):
                tracks[0] = dict(tracks[0], path=self._srt_for_burn(tracks[0]))
            ass_files = [t["path"] for t in tracks if str(t["path"]).endswith(".ass")]
            fmode = "subset" if mode == "burn" else vc.fonts
            gaiji_ttf, _ = self._arib_gaiji()
            extra_fonts = {"NyaSubAribGaiji": gaiji_ttf} if gaiji_ttf else None
            files, notes = video.collect_fonts(ass_files, self.proj.media(f"{mode}_fonts"), fmode, extra_fonts=extra_fonts)
            for n in notes:
                log(n)
            if files:
                kb = sum(f.stat().st_size for f in files) // 1024
                log(f"字体：{', '.join(f.name for f in files)}（{'子集，' if fmode == 'subset' else ''}共 {kb} KB）")
            t0 = time.time()
            try:
                if mode == "mux":
                    log(f"封装 MKV：{len(tracks)} 条字幕轨（{'、'.join(t['title'] for t in tracks)}）")
                    video.mux(self.proj.video, tracks, out, files, vc.keep_subs, vinfo, duration, self.cancel)
                    enc = "copy"
                else:
                    _, enc = video.burn(self.proj.video, tracks[0]["path"], files, out, vinfo, vc.encoder, vc.quality,
                                        vc.height, duration, self.cancel, self.proj.media("burn"),
                                        bit_depth=vc.bit_depth, color_709=vc.color_709,
                                        extra_args=vc.extra_args, extra_vf=vc.extra_vf,
                                        resumable=vc.resumable)
            except video.Stopped:
                log("已取消输出视频")
                raise Cancelled()
            mb = out.stat().st_size / 1e6
            log(f"已输出视频：{out.name}（{mb:.0f} MB，用时 {time.time() - t0:.0f}s）")
            return {"file": out.name, "tracks": [{k: t[k] for k in ("lang", "title", "profile") if k in t}
                                                 | ({"default": True} if t.get("default") else {}) for t in tracks],
                    "fonts": [f.name for f in files], "encoder": enc}
        return self.stage(mode, do, force=not out.exists())


def _slug(text):
    return re.sub(r"[^\w\-]+", "_", text or "").strip("_") or "x"


def apply_edits(cues, edits: dict, src_lang=None):
    """手动修改（字段、拆分 / 合并 / 插入），见 core/edits.py。"""
    from .edits import apply

    return apply(cues, edits, src_lang)


def process(video, cfg, opts: Options, config_files=()):
    return Run(video, cfg, opts, config_files).run()
