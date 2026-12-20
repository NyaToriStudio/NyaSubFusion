//! Windows 无人值守自动更新引擎（静默 NSIS + O(1) 原地备份回滚 + 独立悬浮进度窗）。
//!
//! 流程：
//! 1. `updater::download_verified()` 下载并校验 `*-setup.exe` 的 SHA-256。
//! 2. `launch_windows_installer()` 将当前轻量级 Tauri 壳复制到 `%TEMP%\NyaSubFusion-update\`：
//!    - 启动独立悬浮进度窗（`nyasubfusion-update-hud.exe --update-hud ...`，使用独立 WebView2 数据目录）；
//!    - 启动独立更新进程（`nyasubfusion-updater-<pid>.exe --apply-windows-update ...`，脱离作业对象）。
//! 3. 主应用正常退出（`stop_core` 关闭 `nyasub-core.exe`）。
//! 4. 独立更新进程执行 `apply_windows_update()`：
//!    - 持有 `updating.lock`，防止用户在更新期间误点快捷方式冲突；
//!    - 等待旧进程退出，同盘 O(1) `rename` 备份 `core/` -> `.core.bak` 并备份主程序 `.exe.bak`；
//!    - 静默运行自定义 NSIS 安装包（`/S /UPDATE /D=<install_dir>`），不弹出安装/卸载窗口，无需手动点击；
//!    - 校验退出码及新版本 `--nyasub-version`；失败则自动从 `.core.bak`/`.exe.bak` 恢复旧版本；
//!    - 释放 `updating.lock`，自动重新启动 `NyaSubFusion`，HUD 完成后自动关闭。

use std::fs::{self, File, OpenOptions};
use std::io::Write;
use std::os::windows::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{Duration, Instant, SystemTime};

use crate::updater::{self, CURRENT};

const DETACHED_PROCESS: u32 = 0x0000_0008;
const CREATE_NEW_PROCESS_GROUP: u32 = 0x0000_0200;
const CREATE_NO_WINDOW: u32 = 0x0800_0000;
const CREATE_BREAKAWAY_FROM_JOB: u32 = 0x0100_0000;

pub fn user_update_dir() -> PathBuf {
    std::env::temp_dir().join("NyaSubFusion-update")
}

pub fn update_lock_path() -> PathBuf {
    user_update_dir().join("updating.lock")
}

pub fn update_status_path() -> PathBuf {
    user_update_dir().join("update-status.json")
}

pub fn install_blocker_windows() -> Option<String> {
    let exe = match std::env::current_exe() {
        Ok(p) => p,
        Err(_) => return Some("无法定位当前程序路径，请前往发布页手动下载".into()),
    };
    let installed = exe
        .parent()
        .map(|d| d.join("uninstall.exe").is_file())
        .unwrap_or(false);
    if !installed {
        return Some("当前不是安装版（找不到 uninstall.exe），请前往发布页下载安装包更新".into());
    }
    None
}

// ---------------------------------------------------------------- 更新锁

struct UpdateLockGuard {
    path: PathBuf,
}

impl UpdateLockGuard {
    fn acquire(path: &Path) -> Self {
        if let Some(parent) = path.parent() {
            let _ = fs::create_dir_all(parent);
        }
        let _ = fs::write(path, std::process::id().to_string());
        Self {
            path: path.to_path_buf(),
        }
    }
}

impl Drop for UpdateLockGuard {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.path);
    }
}

pub fn is_update_in_progress() -> bool {
    lock_is_active(&update_lock_path())
}

fn lock_is_active(path: &Path) -> bool {
    let Ok(meta) = fs::metadata(path) else {
        return false;
    };
    if let Ok(modified) = meta.modified() {
        if let Ok(age) = SystemTime::now().duration_since(modified) {
            if age > Duration::from_secs(300) {
                return false;
            }
        }
    }
    let Ok(text) = fs::read_to_string(path) else {
        return false;
    };
    let Ok(pid) = text.trim().parse::<u32>() else {
        return false;
    };
    pid_is_alive(pid)
}

fn pid_is_alive(pid: u32) -> bool {
    const SYNCHRONIZE: u32 = 0x0010_0000;
    const WAIT_TIMEOUT: u32 = 0x0000_0102;
    extern "system" {
        fn OpenProcess(
            desired_access: u32,
            inherit_handle: i32,
            process_id: u32,
        ) -> *mut std::ffi::c_void;
        fn WaitForSingleObject(handle: *mut std::ffi::c_void, millis: u32) -> u32;
        fn CloseHandle(handle: *mut std::ffi::c_void) -> i32;
    }
    if pid == 0 {
        return false;
    }
    // SAFETY: Standard Win32 process handle lifecycle.
    unsafe {
        let h = OpenProcess(SYNCHRONIZE, 0, pid);
        if h.is_null() {
            return false;
        }
        let alive = WaitForSingleObject(h, 0) == WAIT_TIMEOUT;
        CloseHandle(h);
        alive
    }
}

fn wait_pid_exit(pid: u32, timeout: Duration) -> bool {
    if pid == 0 {
        return true;
    }
    let deadline = Instant::now() + timeout;
    loop {
        if !pid_is_alive(pid) {
            return true;
        }
        if Instant::now() >= deadline {
            return false;
        }
        std::thread::sleep(Duration::from_millis(200));
    }
}

// ---------------------------------------------------------------- 独立悬浮进度窗

fn clean_stale_helpers(dir: &Path) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    let me = std::process::id().to_string();
    for entry in entries.flatten() {
        let path = entry.path();
        if let Some(name) = path.file_name().and_then(|s| s.to_str()) {
            if (name.starts_with("nyasubfusion-updater-") || name.starts_with("nyasubfusion-update-hud-"))
                && !name.contains(&me)
            {
                let _ = fs::remove_file(&path);
            }
        }
    }
}

fn spawn_detached_hud(exe: &Path, status_path: &Path, from: &str, to: &str) -> Result<(), String> {
    let dir = user_update_dir();
    fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
    let hud_bin = dir.join(format!("nyasubfusion-update-hud-{}.exe", std::process::id()));
    fs::copy(exe, &hud_bin).map_err(|e| e.to_string())?;
    let webview_dir = dir.join("hud-webview2");

    let spawn = |flags: u32| {
        Command::new(&hud_bin)
            .arg("--update-hud")
            .arg(status_path)
            .args(["--from", from, "--to", to])
            .env("WEBVIEW2_USER_DATA_FOLDER", &webview_dir)
            .creation_flags(flags)
            .spawn()
    };
    spawn(CREATE_NEW_PROCESS_GROUP | CREATE_BREAKAWAY_FROM_JOB)
        .or_else(|_| spawn(CREATE_NEW_PROCESS_GROUP))
        .map(|_| ())
        .map_err(|e| e.to_string())
}

pub fn cleanup_hud_self() {
    // Windows 下无法删除自身正在运行的 exe；由下次启动更新时 clean_stale_helpers 清理
}

// ---------------------------------------------------------------- 启动独立更新进程

#[derive(Debug, Clone)]
struct WinUpdateOpts {
    installer: PathBuf,
    install_dir: PathBuf,
    exe_name: String,
    from: String,
    to: String,
    wait_pid: Option<u32>,
    status_file: Option<PathBuf>,
    lock_file: PathBuf,
}

fn parse_opts(args: &[String]) -> Result<WinUpdateOpts, String> {
    let get = |flag: &str| -> Option<String> {
        let i = args.iter().position(|a| a == flag)?;
        args.get(i + 1).cloned()
    };
    let req = |flag: &str| -> Result<String, String> {
        get(flag).ok_or_else(|| format!("缺少参数 {flag}"))
    };
    Ok(WinUpdateOpts {
        installer: PathBuf::from(req("--installer")?),
        install_dir: PathBuf::from(req("--install-dir")?),
        exe_name: get("--exe-name").unwrap_or_else(|| "nyasubfusion.exe".into()),
        from: req("--from")?,
        to: req("--to")?,
        wait_pid: get("--wait-pid").and_then(|s| s.parse().ok()),
        status_file: get("--status-file").map(PathBuf::from),
        lock_file: get("--lock-file")
            .map(PathBuf::from)
            .unwrap_or_else(update_lock_path),
    })
}

pub fn launch_windows_installer(installer_path: &Path, target_version: &str) -> Result<(), String> {
    let exe = std::env::current_exe().map_err(|e| format!("找不到程序位置：{e}"))?;
    let install_dir = exe.parent().ok_or("找不到安装目录")?;
    if !install_dir.join("uninstall.exe").is_file() {
        return Err("当前不是安装版（找不到 uninstall.exe），请前往发布页下载安装包更新".into());
    }
    let exe_name = exe
        .file_name()
        .and_then(|n| n.to_str())
        .ok_or("程序文件名无效")?
        .to_string();

    let dir = user_update_dir();
    fs::create_dir_all(&dir).map_err(|e| format!("创建更新目录失败：{e}"))?;
    clean_stale_helpers(&dir);

    let from = updater::clean_ver(CURRENT);
    let to = updater::clean_ver(target_version);
    let status_path = update_status_path();
    let lock_path = update_lock_path();

    updater::write_hud_status(&status_path, &from, &to, 12, "正在准备静默安装…", false, true);
    let _ = spawn_detached_hud(&exe, &status_path, &from, &to);

    let updater_bin = dir.join(format!("nyasubfusion-updater-{}.exe", std::process::id()));
    if let Err(e) = fs::copy(&exe, &updater_bin) {
        let msg = format!("无法准备更新程序：{e}");
        updater::write_hud_status(&status_path, &from, &to, 100, &msg, true, false);
        return Err(msg);
    }

    let spawn = |flags: u32| {
        Command::new(&updater_bin)
            .arg("--apply-windows-update")
            .arg("--installer")
            .arg(installer_path)
            .arg("--install-dir")
            .arg(install_dir)
            .args(["--exe-name", &exe_name, "--from", &from, "--to", &to])
            .args(["--wait-pid", &std::process::id().to_string()])
            .arg("--status-file")
            .arg(&status_path)
            .arg("--lock-file")
            .arg(&lock_path)
            .current_dir(&dir)
            .creation_flags(flags)
            .spawn()
    };
    let base = DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP | CREATE_NO_WINDOW;
    match spawn(base | CREATE_BREAKAWAY_FROM_JOB).or_else(|_| spawn(base)) {
        Ok(child) => {
            let _ = fs::write(&lock_path, child.id().to_string());
            Ok(())
        }
        Err(e) => {
            let msg = format!("无法启动更新程序：{e}");
            updater::write_hud_status(&status_path, &from, &to, 100, &msg, true, false);
            Err(msg)
        }
    }
}

pub fn maybe_handle_windows_cli(args: &[String]) {
    if args.iter().any(|a| a == "--apply-windows-update") {
        let code = match parse_opts(args).and_then(apply_windows_update) {
            Ok(()) => 0,
            Err(e) => {
                eprintln!("{e}");
                1
            }
        };
        std::process::exit(code);
    }
}

// ---------------------------------------------------------------- 执行静默安装与回滚

struct UpdateLogger {
    file: Option<File>,
}

impl UpdateLogger {
    fn open(dir: &Path) -> Self {
        let _ = fs::create_dir_all(dir);
        let file = OpenOptions::new()
            .create(true)
            .append(true)
            .open(dir.join("update.log"))
            .ok();
        Self { file }
    }

    fn line(&mut self, msg: impl AsRef<str>) {
        let ts = chrono::Local::now().format("%Y-%m-%d %H:%M:%S");
        if let Some(f) = &mut self.file {
            let _ = writeln!(f, "{ts} {}", msg.as_ref());
            let _ = f.flush();
        }
    }
}

fn verify_installed_exe(exe: &Path, want_version: &str) -> Result<(), String> {
    if !exe.is_file() {
        return Err(format!("安装后找不到主程序：{}", exe.display()));
    }
    let out = Command::new(exe)
        .arg("--nyasub-version")
        .creation_flags(CREATE_NO_WINDOW)
        .output()
        .map_err(|e| format!("校验新版本启动失败：{e}"))?;
    if !out.status.success() {
        return Err(format!("新版本校验异常退出（代码 {:?}）", out.status.code()));
    }
    let got = updater::clean_ver(&String::from_utf8_lossy(&out.stdout));
    let want = updater::clean_ver(want_version);
    if got != want {
        return Err(format!("安装后版本（{got}）与目标版本（{want}）不一致"));
    }
    Ok(())
}

fn run_silent_nsis(installer: &Path, install_dir: &Path, log: &mut UpdateLogger) -> Result<i32, String> {
    // NSIS 约定：/S 静默安装，/UPDATE 原地升级模式，/D=<dir> 必须位于最后一个参数且不加引号。
    let mut child = Command::new(installer)
        .arg("/S")
        .arg("/UPDATE")
        .raw_arg(format!("/D={}", install_dir.display()))
        .creation_flags(CREATE_NO_WINDOW)
        .spawn()
        .map_err(|e| format!("启动安装程序失败：{e}"))?;
    log.line("silent NSIS installer started");
    let deadline = Instant::now() + Duration::from_secs(15 * 60);
    loop {
        if let Some(st) = child.try_wait().map_err(|e| e.to_string())? {
            let code = st.code().unwrap_or(-1);
            log.line(format!("silent NSIS installer exited with {code}"));
            return Ok(code);
        }
        if Instant::now() > deadline {
            let _ = child.kill();
            return Err("安装程序超时（15 分钟），已终止".into());
        }
        std::thread::sleep(Duration::from_millis(300));
    }
}

fn rename_with_retry(src: &Path, dst: &Path, attempts: usize) -> Result<(), String> {
    let mut last_err = String::new();
    for i in 0..attempts {
        match fs::rename(src, dst) {
            Ok(()) => return Ok(()),
            Err(e) => {
                last_err = e.to_string();
                if i + 1 < attempts {
                    std::thread::sleep(Duration::from_millis(500));
                }
            }
        }
    }
    Err(last_err)
}

fn apply_windows_update(opts: WinUpdateOpts) -> Result<(), String> {
    let dir = user_update_dir();
    let _ = fs::create_dir_all(&dir);
    let lock_guard = UpdateLockGuard::acquire(&opts.lock_file);
    let mut log = UpdateLogger::open(&dir);
    let status = |progress: u8, step: &str, done: bool, ok: bool| {
        if let Some(sf) = &opts.status_file {
            updater::write_hud_status(sf, &opts.from, &opts.to, progress, step, done, ok);
        }
    };

    log.line(format!(
        "apply-windows-update {} -> {}: installer={}, dir={}, wait_pid={:?}",
        opts.from,
        opts.to,
        opts.installer.display(),
        opts.install_dir.display(),
        opts.wait_pid
    ));

    if let Some(pid) = opts.wait_pid {
        status(18, "正在等待旧版本退出…", false, true);
        if !wait_pid_exit(pid, Duration::from_secs(30)) {
            log.line(format!("pid {pid} did not exit within 30s; continuing"));
        }
    }
    // 稍作等待让 nyasub-core.exe 完全释放句柄
    std::thread::sleep(Duration::from_millis(400));

    let main_exe = opts.install_dir.join(&opts.exe_name);
    let core_dir = opts.install_dir.join("core");
    let core_bak = opts.install_dir.join(".core.bak");
    let exe_bak = opts.install_dir.join(".exe.bak");
    let mut backed_up_core = false;
    let mut backed_up_exe = false;

    let res = (|| -> Result<(), String> {
        status(30, "正在备份当前版本…", false, true);
        let _ = fs::remove_dir_all(&core_bak);
        let _ = fs::remove_file(&exe_bak);

        if main_exe.is_file() {
            fs::copy(&main_exe, &exe_bak).map_err(|e| format!("备份主程序失败：{e}"))?;
            backed_up_exe = true;
        }
        if core_dir.is_dir() {
            // 同盘 O(1) 重命名备份 core/，同时验证无进程锁定 core/ 内文件
            if let Err(e) = rename_with_retry(&core_dir, &core_bak, 10) {
                log.line(format!("core rename failed ({e}); stopping lingering nyasub-core.exe"));
                let _ = Command::new("taskkill")
                    .args(["/F", "/IM", "nyasub-core.exe"])
                    .creation_flags(CREATE_NO_WINDOW)
                    .status();
                rename_with_retry(&core_dir, &core_bak, 6)
                    .map_err(|e2| format!("备份旧版内核目录失败（文件仍被占用）：{e2}"))?;
            }
            backed_up_core = true;
        }
        log.line("backed up current version");

        status(50, "正在静默安装新版本…", false, true);
        let code = run_silent_nsis(&opts.installer, &opts.install_dir, &mut log)?;
        if code != 0 {
            return Err(format!("安装程序返回错误代码 {code}"));
        }

        status(82, "正在校验新版本…", false, true);
        verify_installed_exe(&main_exe, &opts.to)?;
        log.line("verified new installed version");
        Ok(())
    })();

    let (ok, final_msg) = match res {
        Ok(()) => {
            log.line("windows update succeeded");
            let _ = fs::remove_dir_all(&core_bak);
            let _ = fs::remove_file(&exe_bak);
            let _ = fs::remove_file(&opts.installer);
            (true, format!("已更新到 {}，正在启动…", opts.to))
        }
        Err(e) => {
            log.line(format!("windows update failed: {e}; rolling back"));
            let mut msg = format!("更新失败：{e}");
            let mut rollback_ok = true;
            if backed_up_core && core_bak.is_dir() {
                let _ = fs::remove_dir_all(&core_dir);
                if let Err(re) = rename_with_retry(&core_bak, &core_dir, 6) {
                    rollback_ok = false;
                    msg.push_str(&format!("（恢复内核失败：{re}）"));
                    log.line(format!("rollback core failed: {re}"));
                }
            }
            if backed_up_exe && exe_bak.is_file() {
                if let Err(re) = fs::copy(&exe_bak, &main_exe) {
                    rollback_ok = false;
                    msg.push_str(&format!("（恢复主程序失败：{re}）"));
                    log.line(format!("rollback exe failed: {re}"));
                } else {
                    let _ = fs::remove_file(&exe_bak);
                }
            }
            if rollback_ok && (backed_up_core || backed_up_exe) {
                msg.push_str(&format!("（已自动恢复到 {}）", opts.from));
                log.line("rollback succeeded");
            }
            (false, msg)
        }
    };

    // 释放锁后再重启新版本
    drop(lock_guard);

    status(
        92,
        if ok {
            "正在重新打开 NyaSubFusion…"
        } else {
            "正在重新打开旧版本…"
        },
        false,
        ok,
    );
    if main_exe.is_file() {
        let _ = Command::new(&main_exe)
            .current_dir(&opts.install_dir)
            .creation_flags(CREATE_NEW_PROCESS_GROUP)
            .spawn();
    }

    status(100, &final_msg, true, ok);

    if ok {
        Ok(())
    } else {
        Err(final_msg)
    }
}
