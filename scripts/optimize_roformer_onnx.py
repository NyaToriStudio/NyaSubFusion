"""把 Mel-Band RoFormer FP32 ONNX 离线改写为「融合注意力（opset 23 Attention）+ 混合精度 FP16」版本。

来源权重：
- KimberleyJSN/melbandroformer（Kim Vocal 2，MIT 协议）
- smank/mel-band-roformer-vocals-onnx（原始 FP32 ONNX，953 MB）

改写内容（零 PyTorch 依赖，纯 ONNX 离线性图转换）：
1. 将 12 层未融合的 `Einsum(Q,K) -> Mul(scale) -> Softmax -> Einsum(attn,V)` 替换为 ONNX opset 23 原生 `Attention`
   （消除每层 1.23 GB 的中间注意力大矩阵，CUDA 与 CPU 均原生支持），并将 `ReduceL2` / `Split` 升级至 opset 18+ 规范；
2. 对 `/model/*` 神经网络主体（band_split、12 层 Transformer、mask_estimators）做混合精度 FP16 转换，
   严格保留 STFT / 复数掩码应用 / ScatterElements / iSTFT 全链路为 FP32，并清理 `onnxconverter_common` 插入的冗余
   `FP32 -> FP16 -> FP32` Cast 对，避免 iSTFT 相位计算下溢产生 NaN；
3. 可选使用真实音频或合成样本校验 CUDA / CPU 输出无 NaN/Inf 及波形 SDR。

依赖（仅离线转换时需要，主程序运行时不需要）：
    uv run --with onnx --with onnxconverter-common python scripts/optimize_roformer_onnx.py <src.onnx> <dst.onnx>
"""
from __future__ import annotations

import argparse
import hashlib
import time
import warnings
from pathlib import Path

import numpy as np


def fuse_attention_opset23(model):
    """将 12 处 Einsum+Mul+Softmax+Einsum_1 注意力子图替换为 ONNX opset 23 原生 Attention。"""
    import onnx
    from onnx import helper, numpy_helper

    nodes = list(model.graph.node)
    by_out = {o: (idx, n) for idx, n in enumerate(nodes) for o in n.output}

    to_remove: set[int] = set()
    replacements: dict[int, onnx.NodeProto] = {}
    replaced = 0

    for idx, n in enumerate(nodes):
        if n.op_type != "Einsum":
            continue
        if helper.get_attribute_value(n.attribute[0]) != b"b h i j, b h j d -> b h i d":
            continue
        sm_out, v_in = n.input[0], n.input[1]
        sm_idx, sm_node = by_out[sm_out]
        if sm_node.op_type != "Softmax":
            raise RuntimeError(f"期望 Softmax，实际为 {sm_node.op_type}")
        mul_idx, mul_node = by_out[sm_node.input[0]]
        if mul_node.op_type != "Mul":
            raise RuntimeError(f"期望 Mul，实际为 {mul_node.op_type}")
        qk_idx, qk_node = by_out[mul_node.input[0]]
        if qk_node.op_type != "Einsum":
            raise RuntimeError(f"期望 Einsum(Q,K)，实际为 {qk_node.op_type}")
        q_in, k_in = qk_node.input[0], qk_node.input[1]

        # scale 子图：Shape(Q) -> Gather(3) -> Cast -> Pow(-0.5)，dim_head = 64 -> scale = 0.125
        pow_idx, pow_node = by_out[mul_node.input[1]]
        cast_idx, cast_node = by_out[pow_node.input[0]]
        c1_idx, _ = by_out[pow_node.input[1]]
        gath_idx, gath_node = by_out[cast_node.input[0]]
        shp_idx, _ = by_out[gath_node.input[0]]
        c0_idx, _ = by_out[gath_node.input[1]]

        to_remove.update((shp_idx, c0_idx, gath_idx, cast_idx, c1_idx, pow_idx, qk_idx, mul_idx, sm_idx, idx))
        replacements[idx] = helper.make_node(
            "Attention",
            inputs=[q_in, k_in, v_in],
            outputs=list(n.output),
            name=n.name.replace("Einsum_1", "FusedAttention"),
            scale=0.125,
        )
        replaced += 1

    if replaced != 12:
        raise RuntimeError(f"期望替换 12 层注意力，实际匹配到 {replaced} 层")

    # opset 17 -> 23 兼容迁移：ReduceL2 axes 属性改为第二输入；无 split 输入的 Split 补 num_outputs
    axes_cache: dict[tuple[int, ...], str] = {}

    def _axes_init(axes_tuple: tuple[int, ...]) -> str:
        if axes_tuple not in axes_cache:
            name = f"__reduce_axes_{'_'.join(str(a) for a in axes_tuple)}"
            model.graph.initializer.append(numpy_helper.from_array(np.array(axes_tuple, dtype=np.int64), name=name))
            axes_cache[axes_tuple] = name
        return axes_cache[axes_tuple]

    new_nodes = []
    for i, n in enumerate(nodes):
        if i in replacements:
            new_nodes.append(replacements[i])
        elif i in to_remove:
            continue
        elif n.op_type == "ReduceL2":
            keepdims = 1
            axes = None
            for a in n.attribute:
                if a.name == "axes":
                    axes = tuple(helper.get_attribute_value(a))
                elif a.name == "keepdims":
                    keepdims = helper.get_attribute_value(a)
            inputs = list(n.input)
            if axes is not None:
                inputs.append(_axes_init(axes))
            new_nodes.append(helper.make_node("ReduceL2", inputs, list(n.output), name=n.name, keepdims=keepdims))
        elif n.op_type == "Split" and len(n.input) == 1 and not any(a.name == "num_outputs" for a in n.attribute):
            n.attribute.append(helper.make_attribute("num_outputs", len(n.output)))
            new_nodes.append(n)
        else:
            new_nodes.append(n)

    del model.graph.node[:]
    model.graph.node.extend(new_nodes)
    for op in model.opset_import:
        if op.domain == "":
            op.version = 23
    model.ir_version = 10
    return model


def convert_mixed_fp16(model):
    """对 /model/* 主干做混合精度 FP16，STFT / 复数掩码 / ScatterElements / iSTFT 保持全链路 FP32。"""
    from onnxconverter_common import float16 as ort_fp16

    keep_nodes = [n.name for n in model.graph.node if not n.name.startswith("/model/")]
    op_block = list(set(ort_fp16.DEFAULT_OP_BLOCK_LIST) | {"ReduceL2", "Atan", "Where", "ScatterElements"})
    del model.graph.value_info[:]

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        m_fp16 = ort_fp16.convert_float_to_float16(
            model,
            keep_io_types=True,
            op_block_list=op_block,
            node_block_list=keep_nodes,
            min_positive_val=1e-7,
            disable_shape_infer=False,
        )

    # 1. 将直接喂给 FusedAttention Q/K 的 Cast(to=FLOAT) 改为 Cast(to=FLOAT16)，与 V 保持同类型
    by_out = {o: n for n in m_fp16.graph.node for o in n.output}
    for n in m_fp16.graph.node:
        if n.op_type == "Attention":
            for inp_name in n.input[:2]:
                src = by_out.get(inp_name)
                if src is not None and src.op_type == "Cast":
                    for a in src.attribute:
                        if a.name == "to" and a.i == 1:
                            a.i = 10  # TensorProto.FLOAT16

    # 2. 旁路并清理相邻 FP32 节点之间被误插的冗余 FP32 -> FP16 -> FP32 Cast 对（防止 iSTFT 相位下溢 NaN）
    nodes = list(m_fp16.graph.node)
    by_out = {o: n for n in nodes for o in n.output}
    bypass: dict[str, str] = {}
    for n in nodes:
        if n.op_type != "Cast":
            continue
        to_t = next((a.i for a in n.attribute if a.name == "to"), None)
        if to_t == 1:  # FLOAT32
            src = by_out.get(n.input[0])
            if src is not None and src.op_type == "Cast":
                src_to = next((a.i for a in src.attribute if a.name == "to"), None)
                if src_to == 10:  # FLOAT16
                    bypass[n.output[0]] = src.input[0]

    for n in nodes:
        for i, x in enumerate(n.input):
            if x in bypass:
                n.input[i] = bypass[x]
    for o in m_fp16.graph.output:
        if o.name in bypass:
            o.name = bypass[o.name]

    used = {o.name for o in m_fp16.graph.output}
    for n in reversed(nodes):
        if any(o in used for o in n.output):
            used.update(n.input)
    pruned = [n for n in nodes if any(o in used for o in n.output)]

    del m_fp16.graph.node[:]
    m_fp16.graph.node.extend(pruned)
    del m_fp16.graph.value_info[:]
    return m_fp16


def _sdr_db(ref: np.ndarray, est: np.ndarray) -> float:
    r64, e64 = ref.astype(np.float64), est.astype(np.float64)
    den = float(np.sum((r64 - e64) ** 2))
    return 999.0 if den < 1e-20 else float(10.0 * np.log10(np.sum(r64 ** 2) / den))


def verify(src_path: Path, dst_path: Path, sample_f32: Path | None = None):
    """用 ONNX Runtime 校验输出无 NaN/Inf 且与原版 FP32 波形高度一致。"""
    import onnxruntime as ort

    if sample_f32 and sample_f32.exists():
        x = np.fromfile(sample_f32, dtype=np.float32).reshape(-1, 2).T[None, :, :].copy()
    else:
        rng = np.random.RandomState(42)
        t = np.arange(352800, dtype=np.float32) / 44100.0
        voice = 0.25 * np.sin(2 * np.pi * 220 * t) + 0.15 * np.sin(2 * np.pi * 440 * t)
        bgm = 0.20 * rng.randn(352800).astype(np.float32)
        x = np.stack([voice + bgm, voice - 0.5 * bgm], axis=0)[None, :, :].astype(np.float32)

    so = ort.SessionOptions()
    so.enable_mem_pattern = False
    has_cuda = "CUDAExecutionProvider" in ort.get_available_providers()
    provs = (
        [("CUDAExecutionProvider", {"cudnn_conv_algo_search": "HEURISTIC", "arena_extend_strategy": "kSameAsRequested"}), "CPUExecutionProvider"]
        if has_cuda else ["CPUExecutionProvider"]
    )

    s_ref = ort.InferenceSession(str(src_path), sess_options=so, providers=provs)
    inp = s_ref.get_inputs()[0].name
    ref = s_ref.run(None, {inp: x})[0][0, 0]
    del s_ref

    s_new = ort.InferenceSession(str(dst_path), sess_options=so, providers=provs)
    t0 = time.perf_counter()
    est = s_new.run(None, {inp: x})[0][0, 0]
    t1 = time.perf_counter()
    est2 = s_new.run(None, {inp: x})[0][0, 0]
    t2 = time.perf_counter()
    z_out = s_new.run(None, {inp: np.zeros_like(x)})[0][0, 0]
    del s_new

    if not (np.isfinite(est).all() and np.isfinite(z_out).all()):
        raise RuntimeError("校验失败：优化后模型输出包含 NaN/Inf")
    sdr = _sdr_db(ref, est2)
    corr = float(np.corrcoef(ref.ravel(), est2.ravel())[0, 1])
    print(f"Verify ({provs[0] if isinstance(provs[0], str) else provs[0][0]}): run0={t1-t0:.3f}s run1={t2-t1:.3f}s | SDR={sdr:.2f} dB | corr={corr:.6f} | max_err={np.max(np.abs(ref - est2)):.6f}")
    if sdr < 45.0:
        raise RuntimeError(f"校验失败：波形一致度过低（SDR={sdr:.2f} dB < 45 dB）")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(4 << 20):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(description="将 Mel-Band RoFormer FP32 ONNX 转为融合注意力 + 混合精度 FP16")
    ap.add_argument("src", type=Path, help="原始 Mel_Band_RoFormer.onnx 路径")
    ap.add_argument("dst", type=Path, help="输出优化后 ONNX 路径")
    ap.add_argument("--fp32-only", action="store_true", help="仅做融合注意力，不转 FP16")
    ap.add_argument("--verify", action="store_true", help="转换后使用 ORT 校验 SDR 与数值稳定性")
    ap.add_argument("--sample-f32", type=Path, default=None, help="可选 8s 44.1kHz stereo f32le 真实音频校验样本")
    args = ap.parse_args()

    import onnx

    t0 = time.perf_counter()
    print(f"Loading {args.src} ({args.src.stat().st_size / 1e6:.1f} MB)...")
    model = onnx.load(str(args.src))
    model = fuse_attention_opset23(model)
    if not args.fp32_only:
        model = convert_mixed_fp16(model)

    args.dst.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(args.dst))
    size = args.dst.stat().st_size
    digest = sha256_file(args.dst)
    print(f"Saved {args.dst} | size={size} bytes ({size / 1e6:.1f} MB) | sha256={digest} | {time.perf_counter()-t0:.1f}s")

    if args.verify:
        verify(args.src, args.dst, args.sample_f32)


if __name__ == "__main__":
    main()
