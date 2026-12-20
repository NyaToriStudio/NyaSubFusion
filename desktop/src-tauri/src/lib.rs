//! NyaSubFusion 桌面壳：启动内核（nyasub-core），等它就绪后把窗口切到内核提供的界面。
//!
//! - 内核只监听 127.0.0.1，用随机 token；token 通过地址栏参数交给界面。
//! - 端口第一次随机选，记下来以后一直用同一个（被占了才换）：界面的本机偏好（布局、倍速、缩放）存在浏览器存储里，
//!   按地址（含端口）分开存，端口每次不一样就每次都丢。
//! - 内核会监视本进程（--parent-pid），壳意外退出时内核也会自己退出。
//! - 退出时先请求内核正常关闭，3 秒后还没退就强制结束。

mod updater;
#[cfg(target_os = "macos")]
mod updater_macos;
#[cfg(windows)]
mod updater_windows;

use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use tauri::{Emitter, Manager, RunEvent, Url, WindowEvent};
use tauri_plugin_dialog::{DialogExt, MessageDialogButtons, MessageDialogKind};
use tauri_plugin_opener::OpenerExt;

struct UpdateState {
    busy: AtomicBool,
    cancel: Arc<AtomicBool>,
}

struct BusyGuard<'a>(&'a AtomicBool);
impl Drop for BusyGuard<'_> {
    fn drop(&mut self) {
        self.0.store(false, Ordering::SeqCst);
    }
}

#[tauri::command]
fn hud_status(hud: tauri::State<'_, updater::HudLaunchArgs>) -> updater::HudStatus {
    updater::read_hud_status(&hud.status_path, &hud.from, &hud.to)
}

#[tauri::command]
fn hud_close(app: tauri::AppHandle) {
    app.exit(0);
}

#[tauri::command]
fn update_get_prefs(app: tauri::AppHandle) -> Result<updater::UpdatePrefsView, String> {
    let dir = app.path().app_data_dir().map_err(|e| e.to_string())?;
    let prefs = updater::load_prefs(&dir);
    let blocker = updater::install_blocker();
    Ok(updater::UpdatePrefsView {
        channel: prefs.effective_channel(),
        auto_check: prefs.auto_check,
        current: updater::CURRENT.to_string(),
        can_install: blocker.is_none(),
        blocker: blocker.unwrap_or_default(),
    })
}

#[tauri::command]
fn update_set_prefs(
    app: tauri::AppHandle,
    channel: Option<String>,
    auto_check: Option<bool>,
) -> Result<updater::UpdatePrefsView, String> {
    let dir = app.path().app_data_dir().map_err(|e| e.to_string())?;
    let mut prefs = updater::load_prefs(&dir);
    if let Some(ch_str) = channel {
        let ch = updater::UpdateChannel::parse(&ch_str)
            .ok_or_else(|| format!("无效的更新通道：{ch_str}"))?;
        prefs.channel = Some(ch);
    }
    if let Some(ac) = auto_check {
        prefs.auto_check = ac;
    }
    updater::save_prefs(&dir, &prefs)?;
    let blocker = updater::install_blocker();
    Ok(updater::UpdatePrefsView {
        channel: prefs.effective_channel(),
        auto_check: prefs.auto_check,
        current: updater::CURRENT.to_string(),
        can_install: blocker.is_none(),
        blocker: blocker.unwrap_or_default(),
    })
}

#[tauri::command]
async fn update_check(
    app: tauri::AppHandle,
    channel: Option<String>,
) -> Result<updater::UpdateCheckResult, String> {
    let dir = app.path().app_data_dir().map_err(|e| e.to_string())?;
    let prefs = updater::load_prefs(&dir);
    let effective = match channel {
        Some(ref s) if !s.trim().is_empty() => {
            updater::UpdateChannel::parse(s).ok_or_else(|| format!("无效的更新通道：{s}"))?
        }
        _ => prefs.effective_channel(),
    };
    updater::check(effective).await
}

#[tauri::command]
fn update_running_jobs(app: tauri::AppHandle) -> usize {
    core_running_count(&app)
}

#[tauri::command]
fn update_cancel(state: tauri::State<'_, UpdateState>) {
    state.cancel.store(true, Ordering::SeqCst);
}

#[tauri::command]
async fn update_install(
    app: tauri::AppHandle,
    version: String,
    channel: Option<String>,
    force: Option<bool>,
) -> Result<(), String> {
    let up_state = app.state::<UpdateState>();
    if up_state.busy.swap(true, Ordering::SeqCst) {
        return Err("已有更新正在下载或安装中".into());
    }
    let _guard = BusyGuard(&up_state.busy);
    up_state.cancel.store(false, Ordering::SeqCst);
    let cancel = up_state.cancel.clone();

    let dir = app.path().app_data_dir().map_err(|e| e.to_string())?;
    let prefs = updater::load_prefs(&dir);
    let effective = match channel {
        Some(ref s) if !s.trim().is_empty() => {
            updater::UpdateChannel::parse(s).ok_or_else(|| format!("无效的更新通道：{s}"))?
        }
        _ => prefs.effective_channel(),
    };

    let emit_app = app.clone();
    let (installer_path, target_ver) =
        updater::download_verified(&version, effective, &cancel, move |ev| {
            let _ = emit_app.emit("nyasub-update-progress", &ev);
        })
        .await?;

    if !force.unwrap_or(false) {
        let running = core_running_count(&app);
        if running > 0 {
            return Err(format!("BUSY:{running}"));
        }
    }

    let _ = app.emit(
        "nyasub-update-progress",
        updater::UpdateProgressEvent {
            phase: "installing".into(),
            downloaded: 0,
            total: None,
            percent: 100,
            message: "校验通过，正在启动无人值守更新程序…".into(),
        },
    );

    updater::launch_installer(&installer_path, &target_ver)?;

    // 允许主程序直接退出，避免再次弹出“确认退出”对话框
    app.state::<Core>().allow_exit.store(true, Ordering::SeqCst);
    let exit_handle = app.clone();
    std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(120));
        exit_handle.exit(0);
    });
    Ok(())
}

#[tauri::command]
fn update_open_url(app: tauri::AppHandle, url: String) -> Result<(), String> {
    let repo = updater::effective_repo();
    let expected_prefix = format!("https://github.com/{repo}/").to_ascii_lowercase();
    if !url.to_ascii_lowercase().starts_with(&expected_prefix) {
        return Err("仅允许打开 NyaSubFusion GitHub 发布页面".into());
    }
    app.opener()
        .open_url(url, None::<&str>)
        .map_err(|e| format!("无法打开浏览器：{e}"))
}

fn run_update_hud(hud: updater::HudLaunchArgs, mut ctx: tauri::Context) {
    // 跳过配置中的主窗口，避免闪烁大窗口
    ctx.config_mut().app.windows.clear();

    let app = tauri::Builder::default()
        .manage(hud)
        .invoke_handler(tauri::generate_handler![hud_status, hud_close])
        .setup(|app| {
            #[cfg(target_os = "macos")]
            app.set_activation_policy(tauri::ActivationPolicy::Accessory);

            let _ = tauri::WebviewWindowBuilder::new(
                app,
                "update-hud",
                tauri::WebviewUrl::App("update-hud.html".into()),
            )
            .title("正在更新 NyaSubFusion")
            .inner_size(404.0, 146.0)
            .resizable(false)
            .decorations(false)
            .always_on_top(true)
            .skip_taskbar(true)
            .center()
            .visible(true)
            .shadow(true)
            .build()?;

            Ok(())
        })
        .build(ctx)
        .expect("启动 NyaSubFusion 更新进度窗失败");

    app.run(|_app, event| {
        if let RunEvent::Exit = event {
            updater::cleanup_hud_self();
        }
    });
}

#[cfg(unix)]
extern "C" {
    fn kill(pid: i32, sig: i32) -> i32;
}

struct Core {
    child: Mutex<Option<Child>>,
    port: Mutex<Option<u16>>,
    token: String,
    allow_exit: AtomicBool,
    confirming_exit: AtomicBool,
}

fn random_token() -> String {
    use std::collections::hash_map::RandomState;
    use std::hash::{BuildHasher, Hasher};
    let mut out = String::new();
    for i in 0..4u64 {
        let mut h = RandomState::new().build_hasher();
        h.write_u64(SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos() as u64 ^ i);
        h.write_u32(std::process::id());
        out.push_str(&format!("{:016x}", h.finish()));
    }
    out
}

/// 内核命令：发布版用打包进来的 core/nyasub-core（Windows 为 .exe）；
/// 开发时可以用 NYASUB_CORE_CMD 指定（例如 "D:\...\.venv\Scripts\python.exe -m nyasub"）。
fn core_command(app: &tauri::AppHandle) -> Result<Command, String> {
    if let Ok(cmd) = std::env::var("NYASUB_CORE_CMD") {
        let mut parts = cmd.split_whitespace();
        let exe = parts.next().ok_or("NYASUB_CORE_CMD 是空的")?;
        let mut c = Command::new(exe);
        c.args(parts);
        return Ok(c);
    }
    #[cfg(windows)]
    const CORE_EXE: &str = "nyasub-core.exe";
    #[cfg(not(windows))]
    const CORE_EXE: &str = "nyasub-core";

    let res = app.path().resource_dir().map_err(|e| e.to_string())?;
    let exe: PathBuf = res.join("core").join(CORE_EXE);
    if exe.exists() {
        return Ok(Command::new(exe));
    }
    // 开发时：仓库里的虚拟环境
    #[cfg(windows)]
    const DEV_PY: &str = "../../.venv/Scripts/python.exe";
    #[cfg(not(windows))]
    const DEV_PY: &str = "../../.venv/bin/python";

    let dev = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(DEV_PY);
    if dev.exists() {
        let mut c = Command::new(dev);
        c.args(["-m", "nyasub"]);
        c.current_dir(PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../.."));
        return Ok(c);
    }
    Err(format!("找不到内核：{}", exe.display()))
}

fn show_error(app: &tauri::AppHandle, msg: &str) {
    if let Some(w) = app.get_webview_window("main") {
        let js = format!("window.showError && window.showError({})", serde_json::to_string(msg).unwrap());
        let _ = w.eval(&js);
    }
}

/// 内核端口：用上次记下的；被占了（或第一次）就让系统挑一个空的，记下来。
fn core_port(app: &tauri::AppHandle) -> u16 {
    let file = app.path().app_data_dir().ok().map(|d| d.join("core_port"));
    let saved = file
        .as_ref()
        .and_then(|f| std::fs::read_to_string(f).ok())
        .and_then(|s| s.trim().parse::<u16>().ok())
        .filter(|&p| p != 0);
    if let Some(p) = saved {
        if TcpListener::bind(("127.0.0.1", p)).is_ok() {
            return p;
        }
    }
    let p = TcpListener::bind(("127.0.0.1", 0))
        .and_then(|l| l.local_addr())
        .map(|a| a.port())
        .unwrap_or(0);
    if let (Some(f), true) = (file, p != 0) {
        if let Some(d) = f.parent() {
            let _ = std::fs::create_dir_all(d);
        }
        let _ = std::fs::write(f, p.to_string());
    }
    p
}

fn start_core(app: tauri::AppHandle) {
    let state = app.state::<Core>();
    let mut cmd = match core_command(&app) {
        Ok(c) => c,
        Err(e) => return show_error(&app, &e),
    };
    let port = core_port(&app).to_string();
    cmd.args(["serve", "--port", &port, "--token", &state.token, "--parent-pid", &std::process::id().to_string()])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x0800_0000); // CREATE_NO_WINDOW：不弹黑窗口
    }
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        cmd.process_group(0); // 独立进程组，退出时一并清理 ffmpeg 等子进程
    }
    let mut child = match cmd.spawn() {
        Ok(c) => c,
        Err(e) => return show_error(&app, &format!("启动内核失败：{e}")),
    };
    let stdout = child.stdout.take().unwrap();
    let stderr = child.stderr.take().unwrap();
    *state.child.lock().unwrap() = Some(child);

    // 内核日志写到应用日志目录，逐行实时落盘便于定位异常或原生崩溃
    let log_dir = app.path().app_log_dir().unwrap_or_else(|_| std::env::temp_dir());
    let _ = std::fs::create_dir_all(&log_dir);
    let log_path = log_dir.join("core.log");
    let err_path = log_dir.join("core.err.log");
    std::thread::spawn(move || {
        let mut ef = std::fs::File::create(&err_path).ok();
        for line in BufReader::new(stderr).lines().map_while(Result::ok) {
            if let Some(f) = ef.as_mut() {
                let _ = writeln!(f, "{line}");
                let _ = f.flush();
            }
        }
    });

    let token = state.token.clone();
    std::thread::spawn(move || {
        let mut log = std::fs::File::create(&log_path).ok();
        let mut ready = false;
        for line in BufReader::new(stdout).lines().map_while(Result::ok) {
            if let Some(f) = log.as_mut() {
                let _ = writeln!(f, "{line}");
                let _ = f.flush();
            }
            if !ready {
                if let Some(json) = line.strip_prefix("NYASUB_READY ") {
                    let port = serde_json::from_str::<serde_json::Value>(json)
                        .ok()
                        .and_then(|v| v["port"].as_u64())
                        .map(|p| p as u16);
                    if let Some(port) = port {
                        ready = true;
                        *app.state::<Core>().port.lock().unwrap() = Some(port);
                        if let Some(w) = app.get_webview_window("main") {
                            let url = format!("http://127.0.0.1:{port}/?token={token}");
                            let _ = w.navigate(Url::parse(&url).unwrap());
                        }
                    }
                }
            }
        }
        let st = app.state::<Core>();
        if !st.allow_exit.load(Ordering::SeqCst) {
            let status_txt = st
                .child
                .lock()
                .ok()
                .and_then(|mut g| g.as_mut().and_then(|c| c.wait().ok()))
                .map(|s| match s.code() {
                    Some(c) => format!("exit code {c} (0x{:08X})", c as u32),
                    None => format!("{s}"),
                })
                .unwrap_or_else(|| "unknown status".to_string());
            if let Some(f) = log.as_mut() {
                let _ = writeln!(f, "[desktop] nyasub-core exited unexpectedly: {status_txt}");
                let _ = f.flush();
            }
        }
        if !ready {
            show_error(&app, &format!("内核没有启动成功，日志：{}", log_path.display()));
        }
    });
}

/// 查询内核当前正在运行的任务数（连不上或未就绪时返回 0）。
fn core_running_count(app: &tauri::AppHandle) -> usize {
    let state = app.state::<Core>();
    let Some(port) = *state.port.lock().unwrap() else {
        return 0;
    };
    let Ok(mut s) = TcpStream::connect_timeout(&([127, 0, 0, 1], port).into(), Duration::from_millis(300)) else {
        return 0;
    };
    let _ = s.set_read_timeout(Some(Duration::from_millis(500)));
    let req = format!(
        "GET /api/health HTTP/1.1\r\nHost: 127.0.0.1\r\nx-nyasub-token: {}\r\nConnection: close\r\n\r\n",
        state.token
    );
    if s.write_all(req.as_bytes()).is_err() {
        return 0;
    }
    let mut resp = String::new();
    let _ = s.read_to_string(&mut resp);
    let Some((_, body)) = resp.split_once("\r\n\r\n") else {
        return 0;
    };
    serde_json::from_str::<serde_json::Value>(body)
        .ok()
        .and_then(|v| v["running"].as_array().map(|a| a.len()))
        .unwrap_or(0)
}

/// 若有任务正在运行，弹出确认框；返回 true 表示应拦截本次关闭/退出。
fn confirm_exit_if_busy(app: &tauri::AppHandle) -> bool {
    let state = app.state::<Core>();
    if state.allow_exit.load(Ordering::SeqCst) {
        return false;
    }
    let n = core_running_count(app);
    if n == 0 {
        return false;
    }
    if state.confirming_exit.swap(true, Ordering::SeqCst) {
        return true;
    }
    let handle = app.clone();
    let msg = format!(
        "当前有 {} 个正在进行的任务（例如压制、识别或翻译），现在退出会立即中断任务。\n\n确定要退出吗？",
        n
    );
    app.dialog()
        .message(msg)
        .title("确认退出 NyaSubFusion")
        .kind(MessageDialogKind::Warning)
        .buttons(MessageDialogButtons::OkCancelCustom("仍然退出".into(), "继续运行".into()))
        .show(move |confirmed| {
            let st = handle.state::<Core>();
            st.confirming_exit.store(false, Ordering::SeqCst);
            if confirmed {
                st.allow_exit.store(true, Ordering::SeqCst);
                handle.exit(0);
            }
        });
    true
}

/// 退出前：请求内核正常关闭（POST /api/shutdown），等最多 3 秒，再强制结束整个进程组。
fn stop_core(app: &tauri::AppHandle) {
    let state = app.state::<Core>();
    let port = *state.port.lock().unwrap();
    if let Some(port) = port {
        if let Ok(mut s) = TcpStream::connect_timeout(&([127, 0, 0, 1], port).into(), Duration::from_millis(500)) {
            let req = format!(
                "POST /api/shutdown HTTP/1.1\r\nHost: 127.0.0.1\r\nx-nyasub-token: {}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
                state.token
            );
            let _ = s.write_all(req.as_bytes());
        }
    }
    let child = state.child.lock().unwrap().take();
    if let Some(mut child) = child {
        let pid = child.id();
        let t0 = Instant::now();
        let mut exited = false;
        while t0.elapsed() < Duration::from_secs(3) {
            if let Ok(Some(_)) = child.try_wait() {
                exited = true;
                break;
            }
            std::thread::sleep(Duration::from_millis(100));
        }
        if !exited {
            let _ = child.kill();
            let _ = child.wait();
        }
        #[cfg(unix)]
        unsafe {
            // 兜底清掉进程组内任何残留子进程（如 ffmpeg 管道）
            kill(-(pid as i32), 9);
        }
        #[cfg(not(unix))]
        let _ = pid;
    }
}

pub fn run() {
    // 优先处理独立更新器 / 版本探针 CLI 参数（命中后直接退出，不初始化 GUI）
    updater::maybe_handle_cli();

    // 独立悬浮更新进度窗（脱离主应用包运行，在主应用退出与重启期间持续显示进度）
    let ctx = tauri::generate_context!();
    if let Some(hud) = updater::parse_hud_args() {
        run_update_hud(hud, ctx);
        return;
    }

    // 正在执行无人值守替换时，避免用户误点图标与更新器争抢单实例锁或文件句柄
    if updater::is_update_in_progress() {
        return;
    }

    tauri::Builder::default()
        .plugin(tauri_plugin_single_instance::init(|app, _args, _cwd| {
            // 已经开着：把窗口拉到前面
            if let Some(w) = app.get_webview_window("main") {
                let _ = w.unminimize();
                let _ = w.set_focus();
            }
        }))
        .plugin(tauri_plugin_dialog::init())
        .plugin(tauri_plugin_opener::init())
        .manage(Core {
            child: Mutex::new(None),
            port: Mutex::new(None),
            token: random_token(),
            allow_exit: AtomicBool::new(false),
            confirming_exit: AtomicBool::new(false),
        })
        .manage(UpdateState {
            busy: AtomicBool::new(false),
            cancel: Arc::new(AtomicBool::new(false)),
        })
        .invoke_handler(tauri::generate_handler![
            update_get_prefs,
            update_set_prefs,
            update_check,
            update_running_jobs,
            update_cancel,
            update_install,
            update_open_url,
        ])
        .setup(|app| {
            start_core(app.handle().clone());
            Ok(())
        })
        .on_window_event(|window, event| {
            if let WindowEvent::CloseRequested { api, .. } = event {
                if confirm_exit_if_busy(window.app_handle()) {
                    api.prevent_close();
                }
            }
        })
        .build(ctx)
        .expect("启动 NyaSubFusion 失败")
        .run(|app, event| match event {
            RunEvent::ExitRequested { api, .. } => {
                if confirm_exit_if_busy(app) {
                    api.prevent_exit();
                }
            }
            RunEvent::Exit => {
                stop_core(app);
            }
            _ => {}
        });
}
