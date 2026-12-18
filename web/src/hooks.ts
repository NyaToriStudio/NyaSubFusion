import { useEffect, useRef, useState } from "react";
import { api, isCancelledError } from "./api";
import { useStore } from "./store";
import type { Preview } from "./types";

/** 某个输出方案的预览排版；切换项目/方案立即加载，编辑导致 version 变化时防抖并取消旧请求。 */
export function usePreview(profile: string | undefined) {
  const s = useStore();
  const [preview, setPreview] = useState<Preview | null>(null);
  const lastKey = useRef("");
  useEffect(() => {
    if (!s.pid) { setPreview(null); lastKey.current = ""; return; }
    const key = `${s.pid}\u0000${profile ?? ""}`;
    const immediate = lastKey.current !== key;
    lastKey.current = key;
    const ctrl = new AbortController();
    let stop = false;
    const fetchPreview = () => {
      api.preview(s.pid!, profile, ctrl.signal)
        .then((p) => { if (!stop) setPreview(p); })
        .catch((e) => { if (!stop && !isCancelledError(e)) s.setError((e as Error).message); });
    };
    const timer = immediate ? 0 : window.setTimeout(fetchPreview, 200);
    if (immediate) fetchPreview();
    return () => {
      stop = true;
      if (timer) clearTimeout(timer);
      ctrl.abort();
    };
  }, [s.pid, profile, s.version]); // eslint-disable-line react-hooks/exhaustive-deps
  return preview;
}

export function usePeaks() {
  const s = useStore();
  const [peaks, setPeaks] = useState<{ per_second: number; peaks: number[]; vocal_peaks?: number[] } | null>(null);
  // 波形只跟音频有关：换一集、运行开始 / 结束（可能刚提取了音频）、还没有波形时才重读；改字幕不用重读（几百 KB）
  const again = peaks ? 0 : s.version;
  useEffect(() => { if (s.pid) api.peaks(s.pid).then(setPeaks).catch(() => setPeaks(null)); }, [s.pid, s.running, again]);
  return peaks;
}
