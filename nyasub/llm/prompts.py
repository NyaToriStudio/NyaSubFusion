"""提示词：按“源语言 → 目标语言”生成，语言相关的要求来自语言包。"""
from ..textutil import fmt_time

SRC_LABEL = {"subs": "字幕", "ocr": "画面字", "telop": "画面字", "info": "画面字", "asr": "语音识别"}


def _background(context: str = "", synopsis: str = "") -> str:
    rows = []
    if context.strip():
        rows.append(f"## 节目说明\n{context.strip()}")
    if synopsis.strip():
        rows.append(f"## 用户录入的本集简介\n{synopsis.strip()}")
    return "\n\n".join(rows) or "（未提供）"


def is_asr_only(items) -> bool:
    """本集候选条目是否全部来自语音识别（无自带字幕、无画面字 OCR）。"""
    return bool(items) and all(it.get("src") == "asr" for it in items)


def is_asr_speech_primary(items) -> bool:
    """本集是否以语音识别为台词主来源（有 asr 且无自带官方字幕 subs；允许含少量画面字 OCR）。"""
    return bool(items) and any(it.get("src") == "asr" for it in items) and not any(it.get("src") == "subs" for it in items)


CONTENT_KIND_LABELS = {
    "documentary": "纪录片",
    "drama": "剧情片 / 电视剧",
    "anime": "动画",
    "variety": "综艺节目",
}


def _kind_hint(content_kind: str = "auto") -> str:
    if content_kind in ("anime", "drama"):
        return ("\n- 类型区分：角色内心独白、回忆自述标为 monologue（保留角色第一人称口吻）；"
                "仅在确为客观第三人称画外解说/预告时才标 narration。")
    if content_kind == "documentary":
        return ("\n- 类型区分：节目画外解说标为 narration；受访者或人物自述标为 dialogue / monologue。")
    return ("\n- 类型区分：角色内心独白或第一人称回忆自述标为 monologue；客观画外解说标为 narration。")


def source_glossary_system(src, context: str = "", synopsis: str = "",
                           asr_only: bool = False, content_kind: str = "auto") -> str:
    """整理阶段（纯源语言）前置扫描：提取源语言概要、体裁语体基调与源语言专名正字/读音（绝不提前猜目标语言译名）。"""
    source_desc = (
        f"给你一集节目里由语音识别得到的全部{src.name}文本（无内封字幕与画面字，专有名词可能有同音错字，请结合节目说明与上下文辨别）。"
        if asr_only else
        f"给你一集节目里出现的全部{src.name}文本（字幕 + 画面字 OCR + 未覆盖语音，可能有错字）。"
    )
    kind_label = CONTENT_KIND_LABELS.get(content_kind, "")
    kind_req = (
        f"已知用户指定节目大类为「{kind_label}」，请在此基础上用一两句话具体概括本集的实际内容体裁与语体构成"
        if kind_label else
        "根据文本自动识别并用一两句话概括本集的内容体裁与语体构成"
    )
    return f"""你是影视字幕的源语言术语整理助手，负责整理本集{src.name}原文脉络与专名正字。
{_background(context, synopsis)}
{source_desc}
请只输出 JSON（不要翻译成其他语言）：
{{"summary": "完全用{src.name} 3~6 句话客观概括本集内容（地点、人物、核心主题；所有专名与特色事物保留{src.name}原文正式写法）",
 "style_profile": "{kind_req}（例如：人文历史纪实，旁白以正式考据语体介绍历史与传统工艺，穿插当地匠人与市民的日常口语方言访谈）",
 "terms": [{{"src": "{src.name}正式写法（不带敬称）", "reading": "准确读音（知道就填）", "type": "地名/人名/团体/场所/物品/方言/其他"}}]}}
要求：
- 只收专有名词、地方特色名物、特定器物工艺名、反复出现的方言词，最多 150 条，按重要程度排序；不要输出任何目标语言译名字段。
- 人名一个都不能漏：节目里出现的每一个人（包括假名名字、昵称）都收一条，src 写不带敬称的正式写法（背景资料或后文正式字幕有对应汉字时用正式汉字），reading 尽量填准确读音。
- 具体场所（店、馆、学校、寺庙、建筑等）type 写“场所”。
- OCR 或语音同音错字明显时，按{src.name}正确写法收录（供后续整理原文时统一写法及注音使用）。
- 本集简介只是背景资料：summary 可以补充能从本集文本确认的地点、人物和主题，不要把没有文本依据的推测写进概要。
- 如果提供了“已有术语表”，其中的条目不要重复输出，只补充新的。"""


def scene_term_rules(src, tgt) -> str:
    """翻译选词与动态专名归档通用规则（普通分段翻译与分组精翻共用）。"""
    return f"""- 选词与语体（宏观基调参考 + 微观多模态场景决定）：
  节目信息中的类型、概要与语体说明仅作宏观大前提参考（同一集内部不同段落、不同对话的语体也会变化）；具体译成什么词，必须结合当前这几句的**画面截图实物形态、听音语气、原句句式与表记（正式解说中的汉字固有专名 vs 日常闲聊中的口语/假名泛称）以及前后文意思**判断：
  - 传统工艺、历史制度、固有文化名物在正式介绍或专指语境下，采用正式专名或权威学名（若{src.name}汉字专名本身符合{tgt.name}规范正字法、辞书有据且表意贴切，保留正式专名或按画面器物真实形制准确译写，严禁硬套指代变窄的现代日常词造成器物失真）；
  - 日常生活对话中的普通器物泛称，按生活口语习惯与画面实物自然表达，不生搬古雅词；
  - 自然动植物、食材物种用{tgt.name}规范通行名或学名，不要含糊译成上位词；当地特有方言叫法首次出现需要解释时可简短括注，之后不再重复。
- 术语统一与动态存档（new_terms）：
  术语表与人物表里已有的译名按表统一（不同的人绝不能混用名字）；
  本批字幕中首次出现、术语表尚未收录、且后续需要跨段落保持统一的**真正专有名词或特定文化名物**（人名、地名、具体场所机构、特定工艺名物等），在输出 JSON 中顺手附上 `"new_terms": [{{"src": "原文正式写法，不带敬称", "tr": "你采用的译名", "type": "人名/地名/场所/物品/其他"}}]`（没有新专名则省略该字段），供后续段落参考沿用；普通日常多义词不要放入 new_terms 锁死全局。{_name_rule(tgt)}{_script_rule(src, tgt)}"""


def glossary_system(src, tgt, context: str = "", synopsis: str = "", asr_only: bool = False) -> str:
    source_desc = (
        f"给你一集节目里由语音识别得到的全部{src.name}文本（无内封字幕与画面字，专有名词可能有同音错字，请结合节目说明与上下文辨别）。"
        if asr_only else
        f"给你一集节目里出现的全部{src.name}文本（字幕 + 画面字 OCR，可能有 OCR 错字）。"
    )
    return f"""你是影视字幕翻译的术语整理助手，负责{src.name}→{tgt.name}。
{_background(context, synopsis)}
{source_desc}
请输出 JSON：
{{"summary": "用中文 3~6 句话概括本集内容（地点、人物、主题）",
 "terms": [{{"src": "原文写法", "reading": "读音（知道就填）", "tr": "{tgt.name}译法", "type": "地名/人名/团体/场所/物品/方言/其他", "note": "可选"}}]}}
要求：
- 只收专有名词、有地方特色的特定名物（不要把普通日常多义词锁进全局表），最多 150 条，按重要程度排序。
- 人名一个都不能漏：节目里出现的每一个人（包括只用片假名 / 平假名写的名字、昵称、称呼里带的名字，比如“キミイさん”）都要收一条，
  src 写不带敬称的正式写法（若背景资料或已有术语表里有对应汉字，用正式汉字），reading 尽量填准确读音（尤其非常规读音的人名），type 写“人名”，note 写清楚是谁（谁的妻子、做什么的），不同的人绝不能混成一个；同一个人的不同写法只收一条。
- 店、餐馆、酒吧、旅馆、学校、车站、公园、寺庙、建筑物等具体场所的名字，type 写“场所”（不要写“其他”）。
- 人名、地名按{tgt.name}的惯用译法；没有惯用译法的给出合适的音译。{_name_rule(tgt)}
- 定下的专名译法全集通用：tr 选最合适的一种，之后专指同一事物时沿用。
- 自然动植物、食材、病名用{tgt.name}规范通行名或学名，不要泛泛地译成上位词（“某某幼虫”“一种鱼”）；
  传统工艺专名、历史文化名物与传统器物：若原汉字专名本身符合{tgt.name}规范正字法、辞书有据且表意准确，优先保留正式专名或按器物真实形制译写，严禁硬套指代变窄的现代日常口语词造成器物失真；
  当地特有的方言叫法：tr 写成“{tgt.name}常用名（当地叫法的音译或直译）”，note 里写清楚是什么。
- tr 就是字幕里直接要用的写法，要简短；不要在 tr 里写长篇解释。{_script_rule(src, tgt)}
- {tgt.prompt_lexicon_rules()}
- OCR 错字明显时按正确写法收录。
- 本集简介只是背景资料。概要可以补充简介里没有、但能从本集字幕、语音或画面材料确认的地点、人物和主题。
- 不要把简介或推测中没有来源的内容写进概要，不要凭简介新增字幕事实。
- 如果提供了“已有术语表”，其中的条目不要重复输出，只补充新的。"""


def _script_rule(src, tgt) -> str:
    """目标语言里不该出现的文字与异体字：术语的译法、译文都必须采用目标语言规范字形。"""
    if tgt.code == "zh-Hans":
        return (f"tr 里不能出现{src.name}假名，也严禁保留日本新字体/异体字或繁体残字（必须使用《通用规范汉字表》标准汉字，例如「飛騨→飞驒」而非日式字「飞騨」），"
                f"括号里的当地叫法也要音译 / 意译成规范{tgt.name}。")
    if tgt.code == "zh-Hant":
        return (f"tr 里不能出现{src.name}假名、简体字或日本独有新字体（必须使用标准正体汉字，例如「飛騨→飛驒」而非「飛騨」），"
                f"括号里的当地叫法也要音译 / 意译成规范{tgt.name}。")
    if tgt.foreign is None:
        return f"tr 必须全部采用规范标准的{tgt.name}书写，不得混入{src.name}异体或错码字符。"
    return (f"tr 里不能出现{tgt.name}观众看不懂的{src.name}文字，全部采用规范标准的{tgt.name}正字法，括号里的当地叫法也要音译 / 意译成{tgt.name}。")


def _name_rule(tgt) -> str:
    if tgt.code == "zh-Hans":
        return ("日本人名、地名采用中国官方与权威通行标准译名，有汉字的必须转为《通用规范汉字表》标准汉字，"
                "严禁原样照抄日本新字体/和制异体字（如「飛騨」官方译名为「飞驒」而非「飞騨」，「渋谷→涩谷」「金沢→金泽」「瀬戸→濑户」「中嶋→中岛」「徳→德」「黒→黑」「歩→步」「穂→穗」）；"
                "只有假名的，按读音选合适的规范汉字音译（女性名用常见的女性用字），不要用罗马字母或英文拼写。")
    if tgt.code == "zh-Hant":
        return ("日本人名、地名采用正体中文官方与权威通行标准译名，必须转为标准正体汉字，严禁照抄日本新字体或简体字（如「飛騨→飛驒」「渋谷→澀谷」「金沢→金澤」「徳→德」「黒→黑」）；"
                "只有假名的按读音选合适的正体汉字音译，不要用罗马字母或英文拼写。")
    if tgt.code == "ko":
        return "人名、地名严格按韩国国立国语院外来语表记法（외래어 표기법）转写为标准韩文谚文（如「飛騨→히다」「東京→도쿄」），不得保留汉字或假名。"
    if tgt.code == "en":
        return "人名、地名采用国际通行官方英文译名或标准 Hepburn 罗马字（如「飛騨→Hida」「東京→Tokyo」），不得保留任何汉字或假名。"
    return f"人名、地名采用{tgt.name}官方或权威通行的标准译名与正字法转写，不得保留未转写的源语言字符。"


def _sound_annotation_rule(num: int, with_tr: bool = False) -> str:
    where = "orig 和 tr 里" if with_tr else "orig 里"
    return (
        f"{num}. 跳过声音说明（仅这一项可以删去字幕里的标注，其余文字仍按第 4 条照抄）："
        "结合上下文判断字幕或其他来源里的声音 / 音效 / 环境音 / 音乐说明（常见于括号标注，如笑声、掌声、欢呼、喊声、叹气、哭声、脚步、环境声、乐器伴奏、背景音乐等）：\n"
        "   - 整条只是声音 / 音效 / 音乐说明、没有实际台词或歌词的（例如「（笑い声）」「（拍手）」「（掛け声）」「（切る音）」「（汽笛）」「♪（祭り囃子）」「[波の音]」「（競りの声）」等），"
        "以及整条只有纯笑声、纯尖叫/喘息或非对话应答的单声哼哼、没有实际话语内容的（例如「フフフフッ｡」「（一同）フフフフフッ｡」「うわあああ！」「ん？」等非应答拟声），"
        "放进 drop，不要输出为 cue（也不要标成 sfx）；但不要擅自删改正常台词开头实际说出的词，以免与语音时间轴错位。\n"
        f"   - 同一条里既有台词或歌词、又夹杂括号声音 / 伴奏说明的（例如「（田中）こんにちは（笑）」「♪ 春が来た（伴奏）」），"
        f"{where}只去掉括号声音说明部分（以及由此剩下的孤立音乐符号 ♪/♬），保留实际台词和歌词。\n"
        "   - 不要误删以下非声音说明内容：说话人或声音来源标注+实际台词（例如「（田中）」「（取材者）」「（一同）いただきま〜す！」「（男性の声）聞こえますか？」「（電話の声）」「（アナウンス）」后面跟着实际台词，以及「⚟」「≪」）、"
        "带着笑声说出来的实际台词（例如「ハハ やめて｡」「（取材者）だめ？ フフッ｡」）、"
        "真正唱出来的歌词（含句首 ♪）、台词 / 旁白本身，以及画面说明文字里的括号注释（例如年份、年龄、补充说明）。"
    )


_ASR_REPEAT_RULE = (
    "5. 语音识别条目：凡未被自带字幕（subs）覆盖且有实际语义的台词、旁白、独白或歌词（歌曲标为 song），按与同期画面字及前句字幕的关系处理：\n"
    "   - 同期画面字是说明文字（info，如标题、节目名、品名、菜名、分类标签、人名条、地名牌、日期、提问条、宣传语、角标）时：说明文字只管作为画面视觉标签独立成一条 info 显示，绝不替代说话字幕——同时段的语音必须保留为说话字幕与该 info 共存，绝不能因画面上有同名说明文字就把语音放进 drop；"
    "尤其当某条语音标有「接续前句缺字字幕 c*」（或明显是前一条自带字幕因画面已有 info 说明字而省掉未打完的同一句句尾短词/专名）时，必须将该前句 subs 与这段句尾 asr 合并成完整的一条 narration / dialogue 字幕（src 列 [c*, a*]，去掉原 subs 末尾因省字留下的「…」「...」等悬停省略号，合并后一屏两行放得下时直接连成完整一句、不要插“｜”分屏，缺字写法参考同期画面字与术语表纠正），同时该画面说明字仍照常单独输出为 info。\n"
    "   - 同期画面字本身就是同一个人说的这句说话台词硬字幕（dialogue / monologue，而非 info 说明标签）时：将该画面字与对应语音合并进同一条 dialogue / monologue（src 同时列出两边 id，orig 以画面硬字幕的正常字句为准，仅在画面字有明显 OCR 错漏字时参考语音纠错，不要用语音识别的口语碎词或同音错字改写已印好的画面硬字幕；若前句自带字幕只打了开头引子、后半句切成了这整句台词硬字幕，这段语音归属后面的台词硬字幕合并去重，不要既补进前句 subs 又保留后句台词硬字幕造成重复）；若一条长句画面硬字幕已浓缩概括了同一人同一轮里的几小段口语碎句，已被概括的多余碎句放进 drop，绝不重复出两条台词。\n"
    "   - 必须保留的真实对话互动或重复：① 另一位说话人紧接前文做出的反问、确认或感叹复述（例如受访者说完一句画面字、该画面字仍在挂屏停留尾段时，采访者接话重复或延展其中词句），属于真实的对话轮次，必须保留为独立 cue；② 同一说话人在前一句说完停顿后、时间错开另起一遍的真实重复呼唤或强调（且无第二条说话字幕覆盖时），也保留为独立 cue。\n"
    "   - 放进 drop 的情况：仅限同一说话人在同一轮发言内已被同期说话字幕（subs 或说话类画面硬字幕）覆盖/浓缩的原声（如同一句里的口头叠词、已被长句硬字幕概括的同句碎段）、无实质内容的单字附和（如「うん」「ええ」「はい」「ね」/"
    '"yeah"/"uh-huh"）、听错乱码与背景噪音。'
)


def chunk_system(src, tgt, context: str, tgt_opts: dict, synopsis: str = "",
                 skip_sound_annotations: bool = False, asr_only: bool = False, content_kind: str = "auto") -> str:
    notes = src.prompt_source_notes()
    types = "dialogue|monologue|narration|info|song" if skip_sound_annotations else "dialogue|monologue|narration|info|song|sfx"
    rule7 = (f"画外音、歌曲按{tgt.name}字幕习惯表达，歌曲前加 ♪；声音 / 音效 / 伴奏说明按第 10 条跳过。"
             if skip_sound_annotations else f"音效、画外音、歌曲按{tgt.name}字幕习惯表达，例如音效写在括号里，歌曲前加 ♪。")
    extra = f"\n{_sound_annotation_rule(10, with_tr=True)}" if skip_sound_annotations else ""
    asr_desc = (
        "- 语音识别（asr）：本集没有自带字幕和画面字，语音识别是唯一主来源，请尽量保留有意义的台词、独白和歌词。"
        if asr_only else
        "- 语音识别（asr）：只列出没有任何字幕覆盖的语音，文字不可靠（尤其方言）。\n"
        "  另外，部分字幕和画面字后面附有「说话人：xxx」（由语音声纹对齐得到），可辅助区分画外解说与现场人物、以及两人交替或接话；\n"
        "  部分条目后面附有「语音参考」，是同一时段语音识别听到的内容，常有听错，只用来帮助纠正 OCR 错字、理解句意，以及在半句字幕与半句画面字合并时对照原声实际说话语序（说话人括号标签放在该人台词开头），不要当成另一句话。"
    )
    rule5 = (
        "5. 语音识别条目是本集唯一主来源：正常台词、独白、外语短句和歌词都应保留成 cue；"
        "只把明显的纯噪音、无意义单字拟声、或确凿的识别幻觉放进 drop，不要因为语句略生硬或夹杂外语就轻易丢弃。"
        if asr_only else _ASR_REPEAT_RULE
    )
    return f"""你是资深{src.name}→{tgt.name}影视字幕译者兼校对。背景资料：
{_background(context, synopsis)}
你会收到一段时间窗口内的全部“候选字幕条目”，来自三个来源：
- 字幕（subs）：视频自带的字幕，文字最可信。注意官方字幕常会省略画面上已经有字的台词。
- 画面字：从画面 OCR 识别的硬字幕，可能有错字、漏字。后面标了在画面中的坐标位置与是否大字，请按语义和版面判断类型：
  说话内容（口语、带语气、是某人说的话）就是台词 dialogue，哪怕它在画面偏左偏右；地名、人名、说明、标题、资料来源才是 info。
{asr_desc}{_kind_hint(content_kind)}
{notes}
你的任务：把这些条目整理成最终字幕，并翻译成{tgt.name}。输出 JSON：
{{"cues": [{{"src": ["c12", "o5"], "type": "{types}", "orig": "整理后的{src.name}原文", "tr": "{tgt.name}译文"}}],
  "drop": ["a3", "o9"],
  "new_terms": [{{"src": "术语表里没有的人名等（原文写法，不带敬称）", "tr": "你采用的译名"}}]}}

规则：
1. 每个输入 id 必须且只能出现一次：要么在某条 cue 的 src 里，要么在 drop 里。
2. 同一句话被拆在字幕和画面字里（半句在这、半句在那），或者两边内容重复时，合并成一条 cue，src 列出全部来源 id；只合并时间上相邻（间隔不超过约 2 秒）的条目。
   同样的话前后说了两遍（内容相同或相近的几条时间前后错开，比如 A 说完一句画面字后，B 紧接着复述、反问或附和一条字幕，哪怕两者尾韵有重叠、或说话人/语气/敬语不同）是两个人各说了一遍，各自成一条 cue，不要合成一条，也不要把画面字 drop 掉；
   内容相同的几条只有同时出现（起止时间基本重合）时，才是同一句话的不同来源、合成一条。
   标了“不同的人在同一时刻说的”的几条字幕是不同的人说的话（一问一答、两个人说同样的话），每条单独成一条 cue，互相不要合并，内容一样也都要保留。
   画面上的说明文字（标题、菜名、人名条、地名牌、店名、提问条、节目角标）代表画面特定位置的视觉标签：无论旁白或台词里有没有念出这几个字，都必须单独成一条 type 为 info 的 cue，与同时段的旁白 / 台词共存（绝不能并进旁白 / 台词，也绝不能因为旁白念过就放进 drop）；
   同一时刻画面上的多块说明文字：若分别指向不同的独立对象（如多人画面中各自标在不同人物旁的名字或称呼、地图上的不同地点、分别标在不同物品上的标签），即使位置接近也各自单独成一条 info，不要合并；若同属同一个视觉信息单元（如同一张信息卡片、同一分栏内被 OCR 拆成几块的文字、或主标题与附属副标题/注释），则合并为一条 info，按版面自然阅读顺序排列；
   相反，画面上的说话台词硬字幕（某人说出的话，哪怕位置偏左、偏右或偏上）若与同时段的字幕（subs）或语音（asr）说的是同一句话，必须合并进同一条 dialogue / narration cue（src 同时列出两边 id）去重，绝不拆成两条重复输出。
3. cue 按时间顺序输出。不要自己编时间，时间由 src 决定。
4. 字幕（subs）是官方文字：orig 里照抄字幕的字，人名等任何字都不要改（只能去掉换行；唯一例外：自带字幕因画面已有 info 说明字而省去了句尾词、与标有「接续前句缺字字幕」的句尾语音合并补全为一整句时，去掉原字幕末尾因省字留下的「…」「...」占位省略号并直接接上补全词，一屏两行放得下时不要插“｜”分屏）。OCR 错字结合上下文、语音参考和术语表纠正后写进 orig。条目里的“ / ”表示原来的换行，orig 和译文里不要写“ / ”或“／”（需要换行用换行符，需要分屏用“｜”；同一条字幕里的“ / ”不是分屏，不要换成“｜”）。
   “ ‖ ”表示这里换了一个人说话（同一条字幕里两个人各说一句）：orig 和译文里两个人的话都用换行符分开，不要接成一句，也不要写“‖”。
{rule5}
6. 画面文字只保留节目后期加上的字幕：采访台词、人名条、地名、说明文字、章节标题、过场大字 / 诗意短句、资料来源。
   注意：章节标题、过场大字和说明卡本来就不需要旁白或台词念出来，只要是在画面上单独停留数秒的后期字幕，即使字数很短也应保留为 info，不要因为没人念就放进 drop。
   同块标题 / Logo 的同名装饰副标：仅当同一个标题或 Logo 块（info）内部同时并列印出两种文字或语种的**同一个名称**，其中附属小字纯粹是该块内{src.name}主标题的同名音译拼写或同义双语对译装饰、不包含任何额外信息时，orig 只保留{src.name}主标题；注意：任何说话句子（dialogue/monologue/narration/song）中夹杂的外语或字母词绝不能删，单独成块的外语标题以及带有独立含义的副标题或说明（如时段、日期状态、版本说明、频道标识、网址、版权署名）也必须完整保留。
   画面里实物上本来就有的字一律放进 drop：地图和古文书上的字、招牌、海报、日历、商品包装和标签、价格牌、手写字、台标。
   拿不准是不是实物字时宁可 drop。绝不能输出“地图文字”“画面文字”之类的占位译文。
7. {rule7}
8. 人名、地名、专有名词、动植物和食物名称严格按术语表统一（同一个名字全集只用一种译法，不同的人不能混用名字）；
   本段第一次出现、术语表里没有的人名 / 地名 / 专有名词，在 new_terms 里给出你采用的译名，后面各段会沿用；术语表里没有的，用{tgt.name}观众最熟悉的常用叫法，
   常用叫法不明确时用学名 / 正式名，不要含糊地译成上位词。当地特有叫法第一次出现时可以在括号里简短注明，之后不再重复注释。
9. {tgt.prompt_target_rules(tgt_opts)}{extra}
{SUBTITLE_FLOW_RULES}"""


def _is_large_display(it) -> bool:
    r = it.get("rect")
    txt = (it.get("text") or "").strip()
    if not r or not txt:
        return False
    lines = [ln.strip() for ln in txt.split("\n") if ln.strip()] or [txt]
    n_lines = len(lines)
    max_chars = max((len(ln) for ln in lines), default=1) or 1
    w, h = r[2] - r[0], r[3] - r[1]
    if it.get("zone") in ("left", "right"):
        return (w / n_lines) >= 0.08 and (h / max_chars) >= 0.07
    return (h / n_lines) >= 0.16 and (w / max_chars) >= 0.062


def _position(it):
    zone = it.get("zone")
    r = it.get("rect")
    coord = f" x{int(round(r[0]*100))}-{int(round(r[2]*100))}% y{int(round(r[1]*100))}-{int(round(r[3]*100))}%" if r else ""
    scale = "，大字" if _is_large_display(it) else ""
    if zone in ("left", "right"):
        return {"left": "左侧竖排", "right": "右侧竖排"}[zone] + coord + scale
    v = {"bottom": "底部", "top": "顶部", "middle": "中部"}.get(zone, "")
    if not r:
        return v
    cx = (r[0] + r[2]) / 2
    h = "居中" if abs(cx - 0.5) < 0.12 else ("偏左" if cx < 0.5 else "偏右")
    return v + h + coord + scale


def lines_text(it) -> str:
    """条目的文字给大模型看：原来的换行写成“ / ”；字幕看得出换了一个人说话的地方写成“ ‖ ”。"""
    ls, vs = it["text"].split("\n"), it.get("voices")
    if not vs or len(vs) != len(ls):
        return " / ".join(ls)
    return ls[0] + "".join((" ‖ " if vs[i] != vs[i - 1] else " / ") + ls[i] for i in range(1, len(ls)))


def item_line(it, asr_only: bool = False) -> str:
    label = SRC_LABEL[it["src"]]
    extra = []
    if it["src"] in ("ocr", "telop", "info"):
        # 不替模型预猜台词或说明：只给客观几何位置与字号尺度，类型由大模型结合语义与画面判断
        extra.append(_position(it))
        if it.get("over_speech"):
            extra.append("同一时间字幕在说别的话")
        if it.get("distinct_from_subs"):
            extra.append("另一次独立发声，勿与同期自带字幕合并")
        if it.get("ocr_score", 1) < 0.85:
            extra.append("OCR 置信度低")
    if it.get("split_from"):  # 原来一条字幕里两个人各说一句，拆开了（见 fusion/speakers.py）
        extra.append("原字幕里和相邻那条是不同的人在同一时刻说的，单独成一条")
    if it["src"] == "asr" and not asr_only:
        if it.get("completes_sub"):
            extra.append(f"接续前句缺字字幕 {it['completes_sub']}")
        extra.append("无自带字幕，同期有画面字" if it.get("ocr_overlap") else "无字幕覆盖")
        if it.get("distinct_from_subs"):
            extra.append("另一次独立发声，勿与同期自带字幕合并")
    if it.get("speaker"):
        extra.append(f"说话人：{it['speaker']}")
    if it["src"] == "asr" and it.get("second_pass"):
        extra.append("补识别：可能是哭喊、歌声，也可能是噪音或幻觉")
    extra = [e for e in extra if e]
    tag = label + (f"（{'，'.join(extra)}）" if extra else "")
    text = lines_text(it)
    hint = f"　〔语音参考：{it['asr_hint']}〕" if it.get("asr_hint") else ""
    return f"[{it['id']}] {fmt_time(it['start'])}-{fmt_time(it['end'])} {tag}：{text}{hint}"


def glossary_text(terms, *, include_untranslated: bool = False) -> str:
    if not terms:
        return "（无）"
    lines = []
    for t in terms[:400]:
        src_txt = (t.get("src") or "").strip()
        if not src_txt:
            continue
        tr_txt = (t.get("tr") or "").strip()
        if not tr_txt and not include_untranslated:
            continue
        r = f"（{t['reading']}）" if t.get("reading") else ""
        # 人工写的备注（手动加的、导入的）以及结构化人物关系一起给；自动整理的备注不给
        note_parts = []
        if t.get("from") in ("manual", "import"):
            if (t.get("note") or "").strip():
                note_parts.append(t["note"].strip())
            if (t.get("relations") or "").strip():
                note_parts.append(t["relations"].strip())
            aliases = [str(a).strip() for a in (t.get("aliases") or []) if str(a).strip()]
            if aliases:
                note_parts.append("别名：" + " / ".join(aliases))
        note = "；".join(note_parts)
        head = f"{src_txt}{r} → {tr_txt}" if tr_txt else f"{src_txt}{r}"
        lines.append(head + (f"　备注：{note}" if note else ""))
    return "\n".join(lines) if lines else "（无）"


def glossary_input(items, known_terms) -> str:
    asr_only = is_asr_only(items)
    seen, lines, total = set(), [], 0
    # 优先收录可靠文字（字幕 + 画面字），预算有富余时再补入无字幕覆盖的语音段，避免纯语音段落里的专名漏收
    ordered = items if asr_only else (
        [it for it in items if it.get("src") != "asr"] + [it for it in items if it.get("src") == "asr"]
    )
    for it in ordered:
        t = it["text"].replace("\n", " ")
        if t in seen:
            continue
        seen.add(t)
        lines.append(t)
        total += len(t)
        if total > 40000:
            break
    known_txt = glossary_text(known_terms, include_untranslated=True) if known_terms else ""
    head = f"## 已有术语表\n{known_txt}\n\n## 本集文本\n" if known_terms and known_txt != "（无）" else ""
    return head + "\n".join(lines)


def chunk_prompt(chunk, gl_text, summary, context_cues, tgt_code, memory=()) -> str:
    """memory：译文记忆（translate.recall），这一段里和前面已经翻好的原文相同 / 很像的条目。"""
    parts = []
    if summary:
        parts.append(f"## 本集概要\n{summary}")
    parts.append(f"## 术语表\n{gl_text}")
    if context_cues:
        parts.append("## 前文（已翻译，仅供衔接参考，不要输出）\n" + "\n".join(
            f"{c['orig']['text'].replace(chr(10), ' / ')} → {c['tr'].get(tgt_code, {}).get('text', '')}"
            for c in context_cues))
    if memory:
        flat = lambda t: t.replace("\n", " / ")
        parts.append("## 前面出现过的相同 / 相近原文（译文记忆，仅供参考，不要输出）\n"
                     "意思和场景都相同（同一个标题、同一件事、前后呼应的同一句话）就沿用前面的译法，保持全集一致；"
                     "场景变了、指的不是同一回事，按本段的意思译，不要硬套。看前后句判断。\n" + "\n".join(
                         f"[{iid}] 前面 {fmt_time(t)}：{flat(o)} → {tr}　〔前一句：{flat(p) or '（无）'}　后一句：{flat(n) or '（无）'}〕"
                         for iid, t, o, tr, p, n in memory))
    parts.append("## 本段候选条目\n" + "\n".join(item_line(it) for it in chunk))
    parts.append("请按规则输出 JSON。")
    return "\n\n".join(parts)


# ---------- 整理（只出原文）→ 翻译（只翻一次）。上面的 chunk_system / chunk_prompt 是两件事一起做的，导出任务模式还在用 ----------
def organize_system(src, context: str, synopsis: str = "",
                    skip_sound_annotations: bool = False, asr_only: bool = False,
                    merge_asr_speech: bool | None = None, content_kind: str = "auto") -> str:
    if merge_asr_speech is None:
        merge_asr_speech = asr_only
    notes = src.prompt_source_notes(with_tr=False)
    types = "dialogue|monologue|narration|info|song" if skip_sound_annotations else "dialogue|monologue|narration|info|song|sfx"
    extra = f"\n{_sound_annotation_rule(8, with_tr=False)}" if skip_sound_annotations else ""
    asr_desc = (
        "- 语音识别（asr）：本集没有自带字幕和画面字，语音识别是唯一主来源，请尽量保留有意义的台词、独白和歌词。"
        if asr_only else
        "- 语音识别（asr）：只列出没有任何字幕覆盖的语音，文字不可靠（尤其方言）。\n"
        "  另外，部分字幕和画面字后面附有「说话人：xxx」（由语音声纹对齐得到），可辅助区分画外解说与现场人物、以及两人交替或接话；\n"
        "  部分条目后面附有「语音参考」，是同一时段语音识别听到的内容，常有听错，只用来帮助纠正 OCR 错字、理解句意，以及在半句字幕与半句画面字合并时对照原声实际说话语序（说话人括号标签放在该人台词开头），不要当成另一句话。"
    )
    rule5 = (
        "5. 语音识别条目是本集唯一主来源：正常台词、独白、外语短句和歌词都应保留成 cue；"
        "只把明显的纯噪音、无意义单字拟声、或确凿的识别幻觉放进 drop，不要因为语句略生硬或夹杂外语就轻易丢弃。"
        if asr_only else _ASR_REPEAT_RULE
    )
    same_src_rule = (
        "   画面字（o*）前后几条各自成一条 cue，不要把先后出现的画面字强行合并；\n"
        "   语音识别条目（a*）是按语音停顿粗切的，若同一说话人紧接着说出明显属于同一句台词或同一意群的碎段，请像人工字幕组一样按自然阅读节奏保守合屏（src 按顺序列出合并的 a* id，orig 自然连成一句，纯语音合屏里不要塞“｜”）：\n"
        "     - 适合合屏：前段以顿号/逗号/接续助词停顿未说完、紧接着说出的主句或倒装补语、犹豫或断续连续列举的称呼/短词（例如「浜路、」+「荘介、」+「四白。」合成「浜路、荘介、四白。」）、同一人在同一气息内脱口连出的极短寒暄/呼喊+紧随短句（如「こんにちは。」+「犬川ですが。」或「荘兄、」+「教会行ってもいい？」）。\n"
        "     - 合屏上限：合并后总时长尽量不超过约 5.5 秒、原文尽量不超过约 28 字（一般 2～3 条，最多 4 条），且相邻两条间隔一般不超过约 1.8 秒。\n"
        "     - 严禁合屏：确定换了说话人、话题/场景明显切换、两句已是各自完整独立的句子（合并后过长或影响节奏）、歌词（song），或任何画面说明文字（info）。\n"
        "     - 说话人提示：时长不足 0.8 秒的极短语音段声纹容易抖动（可能无标签或偶发错标匿名编号 S*）；若语义、语气与时间上明显是同一人一口气接着说的话（尤其紧接在已命名角色前后），按上下文判断是否合屏，不要只因极短段无标签或匿名 S* 抖动就机械拆碎；但能确定是两位不同角色的一问一答绝不能合并。"
        if merge_asr_speech else
        "   同一个来源里前后几条（原来就是分开的几屏）各自成一条 cue，就算连起来是一句话也不要合并（行尾有“➡”的除外）：要不要合成一条，翻译时按译文再定。"
    )
    rule4_split = (
        "（需要换行用换行符；跨来源合并字幕与画面字时在交界处用“｜”分屏，纯语音条目 a* 合屏成一句时直接自然连写、不要插“｜”；同一条字幕里的“ / ”不是分屏，不要换成“｜”）"
        if merge_asr_speech else
        "（需要换行用换行符；合并了几条来源时，在来源和来源的交界处用“｜”分屏；同一条字幕里的“ / ”不是分屏，不要换成“｜”）"
    )
    return f"""你是资深{src.name}影视字幕编辑。背景资料：
{_background(context, synopsis)}
你会收到一段时间窗口内的全部“候选字幕条目”，来自三个来源：
- 字幕（subs）：视频自带的字幕，文字最可信。注意官方字幕常会省略画面上已经有字的台词。
- 画面字：从画面 OCR 识别的硬字幕，可能有错字、漏字。后面标了在画面中的坐标位置与是否大字，请按语义和版面判断类型：
  说话内容（口语、带语气、是某人说的话）就是台词 dialogue，哪怕它在画面偏左偏右；地名、人名、说明、标题、资料来源才是 info。
{asr_desc}{_kind_hint(content_kind)}
{notes}
你的任务：只整理{src.name}原文（不翻译），把这些条目整理成一条条字幕。输出 JSON：
{{"cues": [{{"src": ["c12", "o5"], "type": "{types}", "orig": "整理后的{src.name}原文"}}],
  "drop": ["a3", "o9"]}}

规则：
1. 每个输入 id 必须且只能出现一次：要么在某条 cue 的 src 里，要么在 drop 里。
2. 同一句话被拆在字幕和画面字里（半句在这、半句在那），或者两边内容重复时，合并成一条 cue，src 列出全部来源 id；只合并时间上相邻（间隔不超过约 2 秒）的条目。
{same_src_rule}
   画面上先后出现的几块说明文字（演职员表一张张换、标签一个个出来）也各自成一条，不要用“｜”接成一条；
   同一块字被识别成了几条（内容重复、两行被分开识别、同一张演职员表读了两遍）才合成一条，orig 里只写一遍。
   同一时刻画面上的多块说明文字：若分别指向画面中不同的独立对象（如多人画面中各自标在不同人物旁的名字或称呼、地图上的不同地点、分别标在不同物品上的标签），即使位置接近也必须各自单独成一条 info，不要强行合并；若同属同一个视觉信息单元（如同一张信息卡片、同一分栏内被 OCR 拆成几块的文字、或主标题与附属副标题/注释），则合并为一条 info，orig 行序须严格按该版面的自然阅读顺序排列，不要颠倒。
   同样的话前后说了两遍（内容相同或相近的几条时间前后错开，比如 A 说完一句画面字后，B 紧接着复述、反问或附和一条字幕，哪怕两者尾韵有重叠、或说话人/语气/敬语不同）是两个人各说了一遍，各自成一条 cue，不要合成一条，也不要把画面字 drop 掉；
   内容相同的几条只有同时出现（起止时间基本重合）时，才是同一句话的不同来源、合成一条。
   标了“不同的人在同一时刻说的”的几条字幕是不同的人说的话（一问一答、两个人说同样的话），每条单独成一条 cue，互相不要合并，内容一样也都要保留。
   画面上的说明文字（标题、菜名、人名条、地名牌、店名、提问条、节目角标）代表画面特定位置的视觉标签：无论旁白或台词里有没有念出这几个字，都必须单独成一条 type 为 info 的 cue，与同时段的旁白 / 台词共存（绝不能并进旁白 / 台词，也绝不能因为旁白念过就放进 drop）；
   同一时刻画面上的多块说明文字：若分别指向不同的独立对象（如多人画面中各自标在不同人物旁的名字或称呼、地图上的不同地点、分别标在不同物品上的标签），即使位置接近也各自单独成一条 info，不要合并；若同属同一个视觉信息单元（如同一张信息卡片、同一分栏内被 OCR 拆成几块的文字、或主标题与附属副标题/注释），则合并为一条 info，按版面自然阅读顺序排列；
   相反，画面上的说话台词硬字幕（某人说出的话，哪怕位置偏左、偏右或偏上）若与同时段的字幕（subs）或语音（asr）说的是同一句话，必须合并进同一条 dialogue / narration cue（src 同时列出两边 id）去重，绝不拆成两条重复输出。
3. cue 按时间顺序输出。不要自己编时间，时间由 src 决定。
4. 字幕（subs）是官方文字：orig 里照抄字幕的字，人名等任何字都不要改（只能去掉换行；唯一例外：自带字幕因画面已有 info 说明字而省去了句尾词、与标有「接续前句缺字字幕」的句尾语音合并补全为一整句时，去掉原字幕末尾因省字留下的「…」「...」占位省略号并直接接上补全词，一屏两行放得下时不要插“｜”分屏）。OCR 错字结合上下文、语音参考和术语表纠正后写进 orig。
   条目里的“ / ”表示原来的换行，orig 里不要写“ / ”或“／”{rule4_split}。
   “ ‖ ”表示这里换了一个人说话（同一条字幕里两个人各说一句）：orig 里两个人的话用换行符分开，不要接成一句，也不要写“‖”。
{rule5}
6. 画面文字只保留节目后期加上的字幕：采访台词、人名条、地名、说明文字、章节标题、过场大字 / 诗意短句、资料来源。
   注意：章节标题、过场大字和说明卡本来就不需要旁白或台词念出来，只要是在画面上单独停留数秒的后期字幕，即使字数很短也应保留为 info，不要因为没人念就放进 drop。
   同块标题 / Logo 的同名装饰副标：仅当同一个标题或 Logo 块（info）内部同时并列印出两种文字或语种的**同一个名称**，其中附属小字纯粹是该块内{src.name}主标题的同名音译拼写或同义双语对译装饰、不包含任何额外信息时，orig 只保留{src.name}主标题；注意：任何说话句子（dialogue/monologue/narration/song）中夹杂的外语或字母词绝不能删，单独成块的外语标题以及带有独立含义的副标题或说明（如时段、日期状态、版本说明、频道标识、网址、版权署名）也必须完整保留。
   画面里实物上本来就有的字一律放进 drop：地图和古文书上的字、招牌、海报、日历、商品包装和标签、价格牌、手写字、台标。
   拿不准是不是实物字时宁可 drop。
7. 人名、地名、专有名词的原文写法按术语表与背景资料纠正 OCR / 语音识别的错字或假名写法（例如语音识别按读音写成假名的角色名、地名，若在术语表或背景资料中有对应正式汉字写法，须统一改为正式汉字；字幕里的字照抄，不改）。{extra}"""


def organize_prompt(chunk, gl_text, summary, context_cues, asr_only: bool = False) -> str:
    parts = []
    if summary:
        parts.append(f"## 本集概要\n{summary}")
    parts.append(f"## 术语表\n{gl_text}")
    if context_cues:
        parts.append("## 前文（已整理，仅供衔接参考，不要输出）\n" + "\n".join(
            c["orig"]["text"].replace("\n", " / ") for c in context_cues))
    parts.append("## 本段候选条目\n" + "\n".join(item_line(it, asr_only=asr_only) for it in chunk))
    parts.append("请按规则输出 JSON。")
    return "\n\n".join(parts)


ORGANIZE_GRIDS_NOTE = (
    "\n\n## 参考画面拼图\n"
    "附带的 3×3 画面网格拼图（每格约 5 秒，按从左到右、从上到下排列）仅供判断当前场景、人物切换以及台词/旁白/画面说明属性，"
    "不要凭画面编造原文。"
)


KIND = {"narration": "旁白", "monologue": "独白", "dialogue": "对话", "info": "说明", "name": "人名条", "title": "标题", "sfx": "音效", "song": "歌"}


SUBTITLE_FLOW_RULES = """- 每屏译文按目标语言的语序组织，连接词与它引出的分句一起显示，让每屏形成自然的意群。
  同一说话人连续说的同一句话跨相邻屏时，允许将转折、因果等连接成分移到相邻屏，保持整句的逻辑和语气；
  例如日译中「深い海に暮らしていますが｜冬になると…」可译为「生活在深海｜但到了冬季…」；其他语言按各自语法决定连接成分的位置。
  人物、动作、否定、数量等主要信息仍对应原来的屏，不提前透露后文。换人、换话题或有明显长停顿时不要跨屏移动。
  跨字幕条目移动只限本次一起输出的相邻条目；仅供参考的前后文保持原样，连接关系完整保留，避免漏译或重复。"""


def translate_rules(tgt, tgt_opts: dict) -> str:
    """翻译时的合并 / 分屏规则和输出格式（普通翻译和分组翻共用）。"""
    return f"""输出 JSON：{{"items": [{{"ids": ["q12"], "tr": "译文"}}, {{"ids": ["q13", "q14"], "tr": "合成一条的译文"}}]}}，
要翻的每个 id 都要出现且只出现一次；一般一条字幕一项（ids 里只有它自己）。
- 合成一条：同一个人说的一句话被拆在相邻几条字幕里（原来是前后几屏），按原来的分法拆开，{tgt.name}就不通顺（语序要颠倒、半句话没法单独译）时，
  可以把这几条（最多 4 条、连续、都是对话或都是独白或都是旁白、间隔不超过 2 秒，且不是不同说话人）写进同一项的 ids，合成一条翻译；能一条一条译通顺的不要合，标了不同说话人的严禁合并（未标说话人的短句结合上下文判断即可）。
  合成的那条原文就是这几条按顺序用“｜”接起来：译文能按原来的几屏分开就用“｜”分成同样多段（语序可以在段之间微调），实在分不开就写成一段。
- 原文里的“｜”是分屏标记：译文要分成同样多段，每段的主要信息与原文同一段对应。
{SUBTITLE_FLOW_RULES}
- 原文里的“ / ”是原来的换行：译文只在这些地方、或者一行放不下时才换行（JSON 里写作 \\n），不要另加换行；译文里不要写“ / ”。
- 主语与人称：原文已经明确说出第一 / 第二 / 第三人称（如「俺たちは」「僕は」「私は」「君は」）的，必须忠实保留原文人称，绝不能擅自改写成其他人称；
  原文省略主语、没说出“我 / 你 / 他”的，译文一般也不要补；非补不可时先弄清是谁：
  独白（monologue）是角色自己的第一人称心声或回忆；客观旁白（narration）在省略主语时才按第三人称叙述（写“她 / 他”或名字）；
  说话人在讲别人的事（「（妻は）…」是在讲妻子）时主语是那个人；对着动物、别人说的话主语常是“你”。拿不准是谁就不补，宁可照原文省略。
- 原文开头的说话人标签（「（さと子）」「（妻は）」这种括号）要保留，括号里的名字按术语表译；
  「⚟」（画外的声音）、「♪」「➡」这些记号照原样保留在同样的位置。
- 音效、画外音按{tgt.name}字幕习惯写在括号里，歌曲前加 ♪。
- {tgt.prompt_target_rules(tgt_opts)}"""


def translate_system(src, tgt, context: str, tgt_opts: dict) -> str:
    return f"""你是资深{src.name}→{tgt.name}影视字幕译者。节目信息：{context or "（未提供）"}
你会收到一段已经整理好的{src.name}字幕（按时间顺序，带类型），请逐条翻译成{tgt.name}。
{translate_rules(tgt, tgt_opts)}
{scene_term_rules(src, tgt)}"""


def song_split_note(c, tgt_code: str = "") -> str:
    """当单行歌词被拆成前后两条半句（split: first/second）且词库已有整行标准译文时，附上整句标准译文供模型沿用切分。"""
    ref = c.get("song_ref") or {}
    sp = ref.get("split")
    if sp not in ("first", "second"):
        return ""
    ltr_map = ref.get("line_tr")
    if not isinstance(ltr_map, dict) or not ltr_map:
        return ""
    ltr = (ltr_map.get(tgt_code) or next(iter(ltr_map.values()), "")).strip()
    if not ltr:
        return ""
    lorig = (ref.get("line_orig") or "").strip()
    half = "前半句" if sp == "first" else "后半句"
    orig_part = f"「{lorig}」→" if lorig else ""
    return f"　〔歌词整句标准译文：{orig_part}「{ltr}」，本条为{half}，请直接沿用该标准译文切分〕"


def cue_line(c, tgt_code: str = "") -> str:
    from .listen import note_text

    spk = f"　〔说话人：{c['speaker']}〕" if c.get("speaker") else ""
    return (f"[{c['id']}] {fmt_time(c['start'])}-{fmt_time(c['end'])} {KIND.get(c.get('type'), c.get('type'))}："
            f"{c['orig']['text'].replace(chr(10), ' / ')}{spk}{song_split_note(c, tgt_code)}{note_text(c)}")


def translate_prompt(chunk, gl_text, summary, context_cues, tgt_code, memory=()) -> str:
    """chunk：整理好的字幕；context_cues：前面已经翻好的几条；memory：译文记忆（translate.recall）。"""
    parts = []
    if summary:
        parts.append(f"## 本集概要\n{summary}")
    parts.append(f"## 术语表\n{gl_text}")
    if context_cues:
        parts.append("## 前文（已翻译，仅供衔接参考，不要输出）\n" + "\n".join(
            f"{c['orig']['text'].replace(chr(10), ' / ')} → {c.get('tr', {}).get(tgt_code, {}).get('text', '')}"
            for c in context_cues))
    if memory:
        flat = lambda t: t.replace("\n", " / ")
        parts.append("## 前面出现过的相同 / 相近原文（译文记忆，仅供参考，不要输出）\n"
                     "意思和场景都相同（同一个标题、同一件事、前后呼应的同一句话）就沿用前面的译法，保持全集一致；"
                     "场景变了、指的不是同一回事，按本段的意思译，不要硬套。看前后句判断。\n" + "\n".join(
                         f"[{iid}] 前面 {fmt_time(t)}：{flat(o)} → {tr}　〔前一句：{flat(p) or '（无）'}　后一句：{flat(n) or '（无）'}〕"
                         for iid, t, o, tr, p, n in memory))
    parts.append("## 本段字幕\n" + "\n".join(cue_line(c, tgt_code) for c in chunk))
    parts.append("请按要求输出 JSON。")
    return "\n\n".join(parts)


def missing_system(src, tgt, context: str, tgt_opts: dict) -> str:
    return f"""你是资深{src.name}→{tgt.name}影视字幕译者。节目信息：{context or "（未提供）"}
你会收到几条还没有翻译的{src.name}文本（画面上打出的说明、标签、问题概括，或者漏翻的台词），每条附前后已经翻好的字幕作参考。
请把每条翻译成{tgt.name}，输出 JSON：{{"items": [{{"id": "q12", "tr": "译文"}}]}}，每个 id 都要有且只有一条。
画面上的说明文字译得简洁；和前后台词意思重复也照样翻译，不要省略。
人名、地名、专有名词、动植物和食物名称按术语表统一。{tgt.prompt_target_rules(tgt_opts)}
{SUBTITLE_FLOW_RULES}"""


def missing_prompt(cues, idx, gl_text, tgt_code) -> str:
    def line(c, mark=""):
        tr = c.get("tr", {}).get(tgt_code, {}).get("text", "")
        return f"{mark}{c['orig']['text'].replace(chr(10), ' / ')}" + (f" → {tr}" if tr else "")

    blocks = []
    for i in idx:
        c = cues[i]
        ctx = [line(x, "　前后文：") for x in cues[max(0, i - 2): i] + cues[i + 1: i + 3] if x.get("tr")]
        blocks.append(f"[{c['id']}] {fmt_time(c['start'])} {line(c)}" + ("\n" + "\n".join(ctx) if ctx else ""))
    return f"## 术语表\n{gl_text}\n\n## 待翻译\n" + "\n\n".join(blocks) + "\n\n请按要求输出 JSON。"


def extra_target_system(src, tgt, ref, context: str, tgt_opts: dict) -> str:
    return f"""你是资深{src.name}→{tgt.name}影视字幕译者。节目信息：{context or "（未提供）"}
你会收到已经整理好的{src.name}字幕，每条带 id，并附有{ref.name}参考译文（只帮助理解，不要照搬它的措辞）。
请把每条翻译成{tgt.name}，输出 JSON：{{"items": [{{"id": "q12", "tr": "译文"}}]}}，每个 id 都要有且只有一条。
人名、地名、专有名词按术语表统一。{tgt.prompt_target_rules(tgt_opts)}
原文里的“｜”是分段标记，译文要分成同样多段，每段的主要信息与原文同一段对应。
{SUBTITLE_FLOW_RULES}"""


def extra_target_prompt(cues, gl_text, src_code, ref_code) -> str:
    lines = [f"[{c['id']}] {c['orig']['text'].replace(chr(10), ' / ')}　〔参考：{c['tr'].get(ref_code, {}).get('text', '')}〕"
             for c in cues]
    return f"## 术语表\n{gl_text}\n\n## 字幕\n" + "\n".join(lines) + "\n\n请按要求输出 JSON。"


FRAMES_NOTE = """

## 画面截图
每条候选字幕附了一张它出现时的画面（「图 n · id」标在每张图前面）。
截图只用来弄清场景：画面里的人在做什么、说的是什么东西，帮你判断多义词（比如「揚げる」是油炸还是把网 / 东西拉上来）、弄清省略的主语和宾语指的是谁（弄清了也不一定要在译文里补出来）。
不要把画面里看到、但原文没说的内容加进译文。"""
