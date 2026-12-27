//! GitHub Releases 检查更新与下载校验引擎（Windows / macOS）。
//!
//! - 检查更新：查询 GitHub Releases（支持 stable 正式版 / beta 测试版双通道；未显式设置时，
//!   预发布版本默认 beta 通道，正式版本默认 stable 通道）。当 GitHub REST API 匿名限流
//!   （HTTP 403）或不可达时，stable 自动回退到 Release 页面重定向，beta 自动回退到
//!   `releases.atom` 订阅源，并结合 `SHA256SUMS` 完成下载与校验。
//! - 下载校验：先拉取 `SHA256SUMS`，流式下载当前平台安装包并实时推送下载进度，
//!   同时支持取消；校验文件大小与 SHA-256 一致后才允许进入安装阶段。
//! - 自动安装：
//!   - macOS：交由独立更新进程（`updater_macos.rs`）+ 独立悬浮进度窗（`--update-hud`）完成
//!     静默挂载 DMG、备份、原子替换 `.app`（失败自动回滚）与自动重启，无需用户操作。
//!   - Windows：交由独立更新进程（`updater_windows.rs`）+ 独立悬浮进度窗（`--update-hud`）
//!     静默执行自定义 NSIS 安装包（`/S /UPDATE /D=...`，无卸载/安装弹窗，自动清理旧版 `core/`，
//!     失败自动回滚）并自动重启。

use std::fs::{self, File, OpenOptions};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use reqwest::header::{HeaderValue, ACCEPT};
use semver::Version;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

pub const DEFAULT_REPO: &str = match option_env!("NYASUB_UPDATE_REPO") {
    Some(r) => r,
    None => "NyaToriStudio/NyaSubFusion",
};

pub const CURRENT: &str = env!("CARGO_PKG_VERSION");

const GITHUB_API_ACCEPT: &str = "application/vnd.github+json";
const MAX_METADATA_BYTES: u64 = 4 * 1024 * 1024;
const MAX_CHECKSUM_BYTES: u64 = 1024 * 1024;
/// NyaSubFusion 安装包包含 Python 运行时、ONNX/CUDA 与 ffmpeg，体积较大，上限放宽到 2 GiB。
const MAX_INSTALLER_BYTES: u64 = 2 * 1024 * 1024 * 1024;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum UpdateChannel {
    #[default]
    Stable,
    Beta,
}

impl UpdateChannel {
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "stable" => Some(Self::Stable),
            "beta" => Some(Self::Beta),
            _ => None,
        }
    }

    pub fn default_for_version(version: &str) -> Self {
        match Version::parse(version.trim().trim_start_matches('v')) {
            Ok(v) if !v.pre.is_empty() => Self::Beta,
            _ => Self::Stable,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct UpdatePrefs {
    #[serde(default)]
    pub channel: Option<UpdateChannel>,
    #[serde(default = "default_true")]
    pub auto_check: bool,
}

fn default_true() -> bool {
    true
}

impl Default for UpdatePrefs {
    fn default() -> Self {
        Self {
            channel: None,
            auto_check: true,
        }
    }
}

impl UpdatePrefs {
    pub fn effective_channel(&self) -> UpdateChannel {
        self.channel
            .unwrap_or_else(|| UpdateChannel::default_for_version(CURRENT))
    }
}

#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct UpdatePrefsView {
    pub channel: UpdateChannel,
    pub auto_check: bool,
    pub current: String,
    pub can_install: bool,
    pub blocker: String,
}

#[derive(Clone, Debug, Serialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct UpdateCheckResult {
    pub current: String,
    pub latest: Option<String>,
    pub notes: String,
    pub published_at: String,
    pub url: String,
    pub can_install: bool,
    pub reason: String,
    pub channel: UpdateChannel,
    pub asset_name: String,
    pub asset_size: u64,
    pub is_prerelease: bool,
}

#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct UpdateProgressEvent {
    pub phase: String,
    pub downloaded: u64,
    pub total: Option<u64>,
    pub percent: u8,
    pub message: String,
}

#[derive(Clone, Debug, Deserialize)]
struct GitHubAsset {
    name: String,
    browser_download_url: String,
    #[serde(default)]
    size: u64,
}

#[derive(Clone, Debug, Deserialize)]
struct GitHubRelease {
    tag_name: String,
    #[serde(default)]
    body: Option<String>,
    #[serde(default)]
    published_at: Option<String>,
    html_url: String,
    #[serde(default)]
    draft: bool,
    #[serde(default)]
    prerelease: bool,
    #[serde(default)]
    assets: Vec<GitHubAsset>,
}

pub fn effective_repo() -> String {
    std::env::var("NYASUB_UPDATE_REPO")
        .ok()
        .map(|s| s.trim().to_owned())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| DEFAULT_REPO.to_owned())
}

pub fn valid_repo(repo: &str) -> bool {
    let parts: Vec<&str> = repo.split('/').collect();
    parts.len() == 2
        && parts.iter().all(|p| {
            !p.is_empty()
                && p.chars()
                    .all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.'))
        })
}

pub fn is_plain_file_name(name: &str) -> bool {
    !name.is_empty()
        && name.len() <= 240
        && name != "."
        && name != ".."
        && !name.contains('/')
        && !name.contains('\\')
}

pub fn prefs_path(app_data_dir: &Path) -> PathBuf {
    app_data_dir.join("update_prefs.json")
}

pub fn load_prefs(app_data_dir: &Path) -> UpdatePrefs {
    let path = prefs_path(app_data_dir);
    fs::read_to_string(&path)
        .ok()
        .and_then(|s| serde_json::from_str(&s).ok())
        .unwrap_or_default()
}

pub fn save_prefs(app_data_dir: &Path, prefs: &UpdatePrefs) -> Result<(), String> {
    fs::create_dir_all(app_data_dir).map_err(|e| format!("无法创建配置目录：{e}"))?;
    let dst = prefs_path(app_data_dir);
    let tmp = app_data_dir.join("update_prefs.json.tmp");
    let bytes = serde_json::to_vec_pretty(prefs).map_err(|e| e.to_string())?;
    fs::write(&tmp, bytes).map_err(|e| format!("写入更新配置失败：{e}"))?;
    fs::rename(&tmp, &dst).map_err(|e| format!("保存更新配置失败：{e}"))?;
    Ok(())
}

/// 当前构建无法自动安装的原因（`None` 表示支持应用内自动更新）。
pub fn install_blocker() -> Option<String> {
    if cfg!(debug_assertions) {
        return Some("开发版本不支持自动更新，请到发布页手动下载".into());
    }
    #[cfg(windows)]
    {
        crate::updater_windows::install_blocker_windows()
    }
    #[cfg(target_os = "macos")]
    {
        crate::updater_macos::install_blocker_macos()
    }
    #[cfg(not(any(windows, target_os = "macos")))]
    {
        Some("当前平台请前往发布页手动下载新版本".into())
    }
}

pub fn update_dir() -> PathBuf {
    #[cfg(target_os = "macos")]
    {
        crate::updater_macos::user_update_dir()
    }
    #[cfg(windows)]
    {
        crate::updater_windows::user_update_dir()
    }
    #[cfg(not(any(windows, target_os = "macos")))]
    {
        std::env::temp_dir().join("nyasubfusion-update")
    }
}

pub fn is_update_in_progress() -> bool {
    #[cfg(target_os = "macos")]
    {
        crate::updater_macos::is_update_in_progress()
    }
    #[cfg(windows)]
    {
        crate::updater_windows::is_update_in_progress()
    }
    #[cfg(not(any(windows, target_os = "macos")))]
    {
        false
    }
}

/// 在 Tauri 初始化前处理仅供更新器/版本探针使用的命令行参数（命中后直接退出进程）。
pub fn maybe_handle_cli() {
    let args: Vec<String> = std::env::args().collect();
    if args.iter().skip(1).any(|a| a == "--nyasub-version") {
        println!("{CURRENT}");
        let _ = std::io::stdout().flush();
        std::process::exit(0);
    }
    #[cfg(target_os = "macos")]
    crate::updater_macos::maybe_handle_macos_cli(&args);
    #[cfg(windows)]
    crate::updater_windows::maybe_handle_windows_cli(&args);
}

pub fn cleanup_hud_self() {
    #[cfg(target_os = "macos")]
    crate::updater_macos::cleanup_hud_self();
    #[cfg(windows)]
    crate::updater_windows::cleanup_hud_self();
}

pub fn launch_installer(installer_path: &Path, target_version: &str) -> Result<(), String> {
    #[cfg(target_os = "macos")]
    {
        crate::updater_macos::launch_macos_installer(installer_path, target_version)
    }
    #[cfg(windows)]
    {
        crate::updater_windows::launch_windows_installer(installer_path, target_version)
    }
    #[cfg(not(any(windows, target_os = "macos")))]
    {
        let _ = (installer_path, target_version);
        Err("当前平台不支持自动更新".into())
    }
}

// ---------------------------------------------------------------- HTTP & GitHub Releases

fn build_client(use_system_proxy: bool, timeout: Duration) -> Result<reqwest::Client, String> {
    let mut b = reqwest::Client::builder()
        .user_agent(concat!("NyaSubFusion-Updater/", env!("CARGO_PKG_VERSION")))
        .connect_timeout(timeout.min(Duration::from_secs(15)))
        .timeout(timeout);
    if !use_system_proxy {
        b = b.no_proxy();
    }
    b.build().map_err(|e| format!("初始化网络客户端失败：{e}"))
}

async fn successful_get(
    url: &str,
    accept: &'static str,
    label: &str,
    github_api: bool,
    timeout: Duration,
) -> Result<reqwest::Response, String> {
    let mut failures = Vec::new();
    for (use_proxy, mode) in [(true, "系统代理"), (false, "直连")] {
        let client = match build_client(use_proxy, timeout) {
            Ok(c) => c,
            Err(e) => {
                failures.push(format!("{mode}：{e}"));
                continue;
            }
        };
        let mut req = client.get(url).header(ACCEPT, HeaderValue::from_static(accept));
        if github_api {
            req = req.header("X-GitHub-Api-Version", "2022-11-28");
        }
        match req.send().await {
            Ok(resp) if resp.status().is_success() => return Ok(resp),
            Ok(resp) => {
                let status = resp.status();
                let rate_limited = github_api
                    && (status == reqwest::StatusCode::FORBIDDEN
                        || status == reqwest::StatusCode::TOO_MANY_REQUESTS)
                    && resp
                        .headers()
                        .get("x-ratelimit-remaining")
                        .and_then(|v| v.to_str().ok())
                        == Some("0");
                if rate_limited {
                    failures.push(format!("{mode}：GitHub API 匿名限流（HTTP {status}）"));
                } else {
                    failures.push(format!("{mode}：GitHub 返回 HTTP {status}"));
                }
            }
            Err(e) => failures.push(format!("{mode}：{e}")),
        }
    }
    Err(format!("无法{label}（{}）", failures.join("；")))
}

async fn read_limited_bytes(
    mut resp: reqwest::Response,
    max_bytes: u64,
    label: &str,
) -> Result<Vec<u8>, String> {
    if resp.content_length().is_some_and(|l| l > max_bytes) {
        return Err(format!("{label} 体积超出限制"));
    }
    let mut out = Vec::new();
    while let Some(chunk) = resp
        .chunk()
        .await
        .map_err(|e| format!("读取{label}失败：{e}"))?
    {
        if out.len() as u64 + chunk.len() as u64 > max_bytes {
            return Err(format!("{label} 体积超出限制"));
        }
        out.extend_from_slice(&chunk);
    }
    Ok(out)
}

fn api_base() -> String {
    std::env::var("NYASUB_UPDATE_API_BASE")
        .ok()
        .map(|s| s.trim_end_matches('/').to_owned())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "https://api.github.com".to_owned())
}

fn release_version(r: &GitHubRelease, channel: UpdateChannel) -> Result<Version, String> {
    if r.draft {
        return Err("发布是草稿".into());
    }
    let raw = r
        .tag_name
        .trim()
        .strip_prefix('v')
        .ok_or_else(|| format!("发布标签不是 v<版本>：{}", r.tag_name))?;
    let v = Version::parse(raw).map_err(|e| format!("发布版本号无效（{}）：{e}", r.tag_name))?;
    if !v.build.is_empty() {
        return Err("发布版本号不应包含 build metadata".into());
    }
    if channel == UpdateChannel::Stable && (r.prerelease || !v.pre.is_empty()) {
        return Err("正式版通道跳过预发布版本".into());
    }
    Ok(v)
}

pub fn is_newer(candidate: &Version, current: &str) -> bool {
    Version::parse(current.trim().trim_start_matches('v'))
        .map(|cur| *candidate > cur)
        .unwrap_or(false)
}

fn select_latest_beta_release(releases: Vec<GitHubRelease>) -> Result<GitHubRelease, String> {
    releases
        .into_iter()
        .filter(|r| !r.draft)
        .filter_map(|r| {
            let v = release_version(&r, UpdateChannel::Beta).ok()?;
            Some((v, r))
        })
        .max_by(|(a, _), (b, _)| a.cmp(b))
        .map(|(_, r)| r)
        .ok_or_else(|| "没有找到可用的测试版或正式版发布".to_string())
}

fn release_from_web_url(
    repo: &str,
    url: &str,
    channel: UpdateChannel,
) -> Result<GitHubRelease, String> {
    let parsed =
        reqwest::Url::parse(url).map_err(|e| format!("发布页跳转地址无效：{e}"))?;
    if parsed.scheme() != "https" || parsed.host_str() != Some("github.com") {
        return Err("发布页重定向到了非可信域名".into());
    }
    let repo_parts: Vec<&str> = repo.split('/').collect();
    let segs: Vec<&str> = parsed
        .path_segments()
        .map(|s| s.collect())
        .unwrap_or_default();
    if repo_parts.len() != 2
        || segs.len() != 5
        || !segs[0].eq_ignore_ascii_case(repo_parts[0])
        || !segs[1].eq_ignore_ascii_case(repo_parts[1])
        || segs[2] != "releases"
        || segs[3] != "tag"
    {
        return Err("发布页地址格式不符合预期".into());
    }
    let tag_name = segs[4].to_string();
    let is_pre = tag_name
        .trim()
        .strip_prefix('v')
        .and_then(|raw| Version::parse(raw).ok())
        .map(|v| !v.pre.is_empty())
        .unwrap_or(false);
    let rel = GitHubRelease {
        tag_name,
        body: None,
        published_at: None,
        html_url: url.to_string(),
        draft: false,
        prerelease: is_pre,
        assets: Vec::new(),
    };
    release_version(&rel, channel)?;
    Ok(rel)
}

fn xml_unescape(s: &str) -> String {
    s.replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&quot;", "\"")
        .replace("&#39;", "'")
        .replace("&apos;", "'")
        .replace("&amp;", "&")
}

fn extract_xml_tag<'a>(block: &'a str, tag: &str) -> Option<&'a str> {
    let open_prefix = format!("<{tag}");
    let start = block.find(&open_prefix)?;
    let after_prefix = &block[start + open_prefix.len()..];
    // 确认标签名边界（后面必须是 '>' 或空白）
    let first = after_prefix.chars().next()?;
    if first != '>' && !first.is_ascii_whitespace() {
        return None;
    }
    let gt = after_prefix.find('>')?;
    let body = &after_prefix[gt + 1..];
    let close = format!("</{tag}>");
    let end = body.find(&close)?;
    Some(&body[..end])
}

fn extract_atom_link_href(entry: &str) -> Option<String> {
    let mut rest = entry;
    while let Some(pos) = rest.find("<link") {
        let after = &rest[pos + 5..];
        let Some(end) = after.find('>') else {
            break;
        };
        let tag = &after[..end];
        if let Some(hpos) = tag.find("href=\"") {
            let val = &tag[hpos + 6..];
            if let Some(qend) = val.find('"') {
                let href = xml_unescape(&val[..qend]);
                if href.contains("/releases/tag/") {
                    return Some(href);
                }
            }
        }
        rest = &after[end + 1..];
    }
    None
}

fn html_notes_to_text(raw_content: &str) -> String {
    let html = xml_unescape(raw_content);
    let mut out = String::with_capacity(html.len());
    let mut chars = html.chars().peekable();
    while let Some(c) = chars.next() {
        if c == '<' {
            let mut tag = String::new();
            for tc in chars.by_ref() {
                if tc == '>' {
                    break;
                }
                tag.push(tc);
            }
            let lower = tag.trim().to_ascii_lowercase();
            if lower == "li" || lower.starts_with("li ") {
                if !out.ends_with('\n') && !out.is_empty() {
                    out.push('\n');
                }
                out.push_str("- ");
            } else if lower == "br"
                || lower.starts_with("br ")
                || lower == "br/"
                || lower == "/p"
                || lower == "/li"
                || lower == "/div"
                || lower.starts_with("/h")
            {
                if !out.ends_with('\n') && !out.is_empty() {
                    out.push('\n');
                }
            }
        } else {
            out.push(c);
        }
    }
    let decoded = xml_unescape(&out);
    decoded
        .lines()
        .map(str::trim_end)
        .filter(|l| !l.trim().is_empty())
        .collect::<Vec<_>>()
        .join("\n")
}

fn releases_from_atom_feed(repo: &str, xml: &str) -> Vec<GitHubRelease> {
    let mut out = Vec::new();
    let mut rest = xml;
    while let Some(start) = rest.find("<entry>") {
        let after = &rest[start + 7..];
        let Some(end) = after.find("</entry>") else {
            break;
        };
        let entry = &after[..end];
        if let Some(href) = extract_atom_link_href(entry) {
            if let Ok(mut rel) = release_from_web_url(repo, &href, UpdateChannel::Beta) {
                rel.published_at = extract_xml_tag(entry, "updated")
                    .map(|s| s.trim().to_string())
                    .filter(|s| !s.is_empty());
                rel.body = extract_xml_tag(entry, "content")
                    .map(html_notes_to_text)
                    .filter(|s| !s.is_empty());
                out.push(rel);
            }
        }
        rest = &after[end + 8..];
    }
    out
}

async fn fetch_release_assets_from_checksums(
    repo: &str,
    tag_name: &str,
) -> Result<Vec<GitHubAsset>, String> {
    let checksum_url = format!("https://github.com/{repo}/releases/download/{tag_name}/SHA256SUMS");
    let resp = successful_get(
        &checksum_url,
        "application/octet-stream",
        "下载 SHA256SUMS 校验文件",
        false,
        Duration::from_secs(30),
    )
    .await?;
    let bytes = read_limited_bytes(resp, MAX_CHECKSUM_BYTES, "SHA256SUMS").await?;
    let text = std::str::from_utf8(&bytes).map_err(|_| "SHA256SUMS 不是有效的 UTF-8 文本")?;
    let mut assets: Vec<GitHubAsset> = checksum_file_names(text)
        .into_iter()
        .map(|name| GitHubAsset {
            browser_download_url: format!(
                "https://github.com/{repo}/releases/download/{tag_name}/{name}"
            ),
            name,
            size: 0,
        })
        .collect();
    if assets.is_empty() {
        return Err("SHA256SUMS 中未列出有效安装包".into());
    }
    assets.push(GitHubAsset {
        name: "SHA256SUMS".into(),
        browser_download_url: checksum_url,
        size: bytes.len() as u64,
    });
    Ok(assets)
}

async fn fetch_latest_release(
    repo: &str,
    channel: UpdateChannel,
    need_assets: bool,
) -> Result<GitHubRelease, String> {
    if !valid_repo(repo) {
        return Err(format!("更新仓库配置无效：{repo}"));
    }
    let base = api_base();
    match channel {
        UpdateChannel::Stable => {
            let api_url = format!("{base}/repos/{repo}/releases/latest");
            match successful_get(
                &api_url,
                GITHUB_API_ACCEPT,
                "查询最新正式版",
                true,
                Duration::from_secs(15),
            )
            .await
            {
                Ok(resp) => {
                    let bytes = read_limited_bytes(resp, MAX_METADATA_BYTES, "版本信息").await?;
                    let r: GitHubRelease = serde_json::from_slice(&bytes)
                        .map_err(|e| format!("解析 GitHub 发布信息失败：{e}"))?;
                    release_version(&r, UpdateChannel::Stable)?;
                    Ok(r)
                }
                Err(api_err) => {
                    // GitHub API 匿名限流时，通过网页重定向解析最新正式版 tag
                    let web_url = format!("https://github.com/{repo}/releases/latest");
                    let resp = successful_get(
                        &web_url,
                        "text/html",
                        "访问 GitHub 发布页",
                        false,
                        Duration::from_secs(15),
                    )
                    .await
                    .map_err(|web_err| format!("{api_err}；回退发布页也失败：{web_err}"))?;
                    let mut rel =
                        release_from_web_url(repo, resp.url().as_str(), UpdateChannel::Stable)?;
                    if need_assets {
                        rel.assets =
                            fetch_release_assets_from_checksums(repo, &rel.tag_name).await?;
                    }
                    Ok(rel)
                }
            }
        }
        UpdateChannel::Beta => {
            let api_url = format!("{base}/repos/{repo}/releases?per_page=30");
            match successful_get(
                &api_url,
                GITHUB_API_ACCEPT,
                "查询测试版与正式版列表",
                true,
                Duration::from_secs(15),
            )
            .await
            {
                Ok(resp) => {
                    let bytes = read_limited_bytes(resp, MAX_METADATA_BYTES, "版本列表").await?;
                    let list: Vec<GitHubRelease> = serde_json::from_slice(&bytes)
                        .map_err(|e| format!("解析 GitHub 发布列表失败：{e}"))?;
                    select_latest_beta_release(list)
                }
                Err(api_err) => {
                    // GitHub REST API 匿名限流（HTTP 403）或不可达时，自动回退到免限流的 releases.atom 订阅源
                    let atom_url = format!("https://github.com/{repo}/releases.atom");
                    let resp = successful_get(
                        &atom_url,
                        "application/atom+xml, application/xml, text/xml",
                        "访问 GitHub 发布订阅源",
                        false,
                        Duration::from_secs(15),
                    )
                    .await
                    .map_err(|atom_err| format!("{api_err}；回退发布订阅源也失败：{atom_err}"))?;
                    let bytes = read_limited_bytes(resp, MAX_METADATA_BYTES, "发布订阅源").await?;
                    let xml = std::str::from_utf8(&bytes)
                        .map_err(|_| "GitHub 发布订阅源不是有效的 UTF-8 文本")?;
                    let list = releases_from_atom_feed(repo, xml);
                    let mut rel = select_latest_beta_release(list)?;
                    if need_assets {
                        rel.assets =
                            fetch_release_assets_from_checksums(repo, &rel.tag_name).await?;
                    }
                    Ok(rel)
                }
            }
        }
    }
}

fn select_platform_installer<'a>(
    assets: &'a [GitHubAsset],
    os: &str,
    arch: &str,
) -> Option<&'a GitHubAsset> {
    match os {
        "windows" => {
            let markers: &[&str] = match arch {
                "x86_64" => &["_windows_x64-setup.exe", "_x64-setup.exe"],
                "aarch64" => &["_windows_arm64-setup.exe", "_arm64-setup.exe"],
                _ => return None,
            };
            for m in markers {
                if let Some(a) = assets.iter().find(|a| {
                    let lower = a.name.to_ascii_lowercase();
                    is_plain_file_name(&a.name)
                        && lower.starts_with("nyasubfusion_")
                        && lower.ends_with(m)
                }) {
                    return Some(a);
                }
            }
            None
        }
        "macos" => {
            let markers: &[&str] = match arch {
                "aarch64" => &[
                    "_macos_arm64.dmg",
                    "_macos-arm64.dmg",
                    "_macos_aarch64.dmg",
                    "_macos_universal.dmg",
                ],
                "x86_64" => &[
                    "_macos_x64.dmg",
                    "_macos_x86_64.dmg",
                    "_macos-x64.dmg",
                    "_macos_universal.dmg",
                ],
                _ => return None,
            };
            for m in markers {
                if let Some(a) = assets.iter().find(|a| {
                    let lower = a.name.to_ascii_lowercase();
                    is_plain_file_name(&a.name)
                        && lower.starts_with("nyasubfusion_")
                        && lower.ends_with(m)
                }) {
                    return Some(a);
                }
            }
            None
        }
        _ => None,
    }
}

fn validate_asset_url(repo: &str, asset: &GitHubAsset, max_bytes: u64) -> Result<(), String> {
    if !is_plain_file_name(&asset.name) {
        return Err(format!("安装包文件名无效：{}", asset.name));
    }
    if asset.size > max_bytes {
        return Err(format!("{} 大小超出安全上限", asset.name));
    }
    if std::env::var_os("NYASUB_UPDATE_ALLOW_CUSTOM_URL").is_none() {
        let expected = format!("https://github.com/{repo}/releases/download/").to_ascii_lowercase();
        if !asset
            .browser_download_url
            .to_ascii_lowercase()
            .starts_with(&expected)
        {
            return Err(format!("{} 的下载地址不属于可信仓库 {repo}", asset.name));
        }
    }
    Ok(())
}

pub fn checksum_for_file(checksums: &str, file_name: &str) -> Option<String> {
    checksums.lines().find_map(|raw| {
        let line = raw.trim_end_matches('\r').trim();
        let (hash, rest) = line.split_at_checked(64)?;
        if !hash.bytes().all(|b| b.is_ascii_hexdigit()) {
            return None;
        }
        let name = rest
            .strip_prefix("  ")
            .or_else(|| rest.strip_prefix(" *"))?;
        let base = Path::new(name.trim())
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or(name.trim());
        (base == file_name).then(|| hash.to_ascii_lowercase())
    })
}

pub fn checksum_file_names(checksums: &str) -> Vec<String> {
    checksums
        .lines()
        .filter_map(|raw| {
            let line = raw.trim_end_matches('\r').trim();
            let (hash, rest) = line.split_at_checked(64)?;
            if !hash.bytes().all(|b| b.is_ascii_hexdigit()) {
                return None;
            }
            let name = rest
                .strip_prefix("  ")
                .or_else(|| rest.strip_prefix(" *"))?
                .trim();
            is_plain_file_name(name).then(|| name.to_string())
        })
        .collect()
}

pub fn sha256_file(path: &Path) -> Result<String, String> {
    let mut f = File::open(path).map_err(|e| format!("打开 {} 失败：{e}", path.display()))?;
    let mut h = Sha256::new();
    let mut buf = vec![0u8; 64 * 1024];
    loop {
        let n = f.read(&mut buf).map_err(|e| e.to_string())?;
        if n == 0 {
            break;
        }
        h.update(&buf[..n]);
    }
    Ok(hex_lower(&h.finalize()))
}

fn hex_lower(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

fn truncate_chars(text: &str, max_chars: usize) -> String {
    let trimmed = text.trim();
    if trimmed.chars().count() <= max_chars {
        return trimmed.to_string();
    }
    let mut out: String = trimmed.chars().take(max_chars).collect();
    out.push('…');
    out
}

pub async fn check(channel: UpdateChannel) -> Result<UpdateCheckResult, String> {
    let repo = effective_repo();
    let release = fetch_latest_release(&repo, channel, false).await?;
    let latest_ver = release_version(&release, channel)?;
    let newer = is_newer(&latest_ver, CURRENT);
    let blocker = install_blocker();

    let matched_asset =
        select_platform_installer(&release.assets, std::env::consts::OS, std::env::consts::ARCH);
    let has_checksums = release.assets.iter().any(|a| a.name == "SHA256SUMS");

    let (can_install, reason) = if !newer {
        (false, String::new())
    } else if let Some(b) = blocker {
        (false, b)
    } else if !release.assets.is_empty() && matched_asset.is_none() {
        (
            false,
            format!(
                "该版本暂未提供适用于当前系统（{}/{}）的安装包，请前往发布页查看",
                std::env::consts::OS,
                std::env::consts::ARCH
            ),
        )
    } else if !release.assets.is_empty() && !has_checksums {
        (
            false,
            "该版本缺少 SHA256SUMS 校验文件，请前往发布页手动下载".into(),
        )
    } else {
        (true, String::new())
    };

    Ok(UpdateCheckResult {
        current: CURRENT.to_string(),
        latest: newer.then(|| latest_ver.to_string()),
        notes: truncate_chars(release.body.as_deref().unwrap_or_default(), 6000),
        published_at: release.published_at.unwrap_or_default(),
        url: release.html_url,
        can_install,
        reason,
        channel,
        asset_name: matched_asset.map(|a| a.name.clone()).unwrap_or_default(),
        asset_size: matched_asset.map(|a| a.size).unwrap_or(0),
        is_prerelease: release.prerelease || !latest_ver.pre.is_empty(),
    })
}

/// 下载并校验目标版本的安装包，返回本地已校验的文件路径。
pub async fn download_verified<F>(
    expected_version: &str,
    channel: UpdateChannel,
    cancel: &AtomicBool,
    mut on_progress: F,
) -> Result<(PathBuf, String), String>
where
    F: FnMut(UpdateProgressEvent),
{
    if let Some(b) = install_blocker() {
        return Err(b);
    }
    let repo = effective_repo();
    on_progress(UpdateProgressEvent {
        phase: "checking".into(),
        downloaded: 0,
        total: None,
        percent: 0,
        message: "正在获取发布信息与校验文件…".into(),
    });

    let release = fetch_latest_release(&repo, channel, true).await?;
    let latest_ver = release_version(&release, channel)?;
    let target_ver = latest_ver.to_string();
    if !expected_version.is_empty() && target_ver != expected_version.trim().trim_start_matches('v')
    {
        return Err("最新版本已变更，请重新检查更新".into());
    }
    if !is_newer(&latest_ver, CURRENT) {
        return Err("当前已是最新版本".into());
    }

    let installer = select_platform_installer(
        &release.assets,
        std::env::consts::OS,
        std::env::consts::ARCH,
    )
    .ok_or_else(|| {
        format!(
            "发布 {} 没有适用于当前系统（{}/{}）的安装包",
            release.tag_name,
            std::env::consts::OS,
            std::env::consts::ARCH
        )
    })?;
    let sums = release
        .assets
        .iter()
        .find(|a| a.name == "SHA256SUMS")
        .ok_or_else(|| format!("发布 {} 缺少 SHA256SUMS 校验文件", release.tag_name))?;

    validate_asset_url(&repo, installer, MAX_INSTALLER_BYTES)?;
    validate_asset_url(&repo, sums, MAX_CHECKSUM_BYTES)?;

    let sums_resp = successful_get(
        &sums.browser_download_url,
        "application/octet-stream",
        "下载 SHA256SUMS",
        false,
        Duration::from_secs(30),
    )
    .await?;
    let sums_bytes = read_limited_bytes(sums_resp, MAX_CHECKSUM_BYTES, "SHA256SUMS").await?;
    let sums_text =
        std::str::from_utf8(&sums_bytes).map_err(|_| "SHA256SUMS 不是有效的 UTF-8 文本")?;
    let expected_sha = checksum_for_file(sums_text, &installer.name)
        .ok_or_else(|| format!("SHA256SUMS 中未找到 {} 的校验值", installer.name))?;

    let dir = update_dir();
    fs::create_dir_all(&dir).map_err(|e| format!("创建更新目录失败：{e}"))?;
    let dest = dir.join(&installer.name);

    // 若之前已完整下载并校验通过，直接复用
    if dest.is_file() && sha256_file(&dest).ok().as_deref() == Some(expected_sha.as_str()) {
        let total = installer.size.max(
            fs::metadata(&dest)
                .map(|m| m.len())
                .unwrap_or(1),
        );
        on_progress(UpdateProgressEvent {
            phase: "verifying".into(),
            downloaded: total,
            total: Some(total),
            percent: 100,
            message: "已复用本地缓存的安装包（校验通过）".into(),
        });
        return Ok((dest, target_ver));
    }

    let part = dir.join(format!("{}.part-{}", installer.name, std::process::id()));
    let _ = fs::remove_file(&part);

    let dl_res = async {
        let mut resp = successful_get(
            &installer.browser_download_url,
            "application/octet-stream",
            "下载安装包",
            false,
            Duration::from_secs(30 * 60),
        )
        .await?;

        let total = resp
            .content_length()
            .filter(|&l| l > 0)
            .or_else(|| (installer.size > 0).then_some(installer.size));
        if total.is_some_and(|l| l > MAX_INSTALLER_BYTES) {
            return Err("安装包大小超出安全上限".into());
        }

        let mut file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&part)
            .map_err(|e| format!("创建临时下载文件失败：{e}"))?;
        let mut hasher = Sha256::new();
        let mut downloaded: u64 = 0;
        let mut last_emit = Instant::now() - Duration::from_secs(1);

        on_progress(UpdateProgressEvent {
            phase: "downloading".into(),
            downloaded: 0,
            total,
            percent: 0,
            message: format!("正在下载 {}…", installer.name),
        });

        while let Some(chunk) = resp
            .chunk()
            .await
            .map_err(|e| format!("下载安装包中断：{e}"))?
        {
            if cancel.load(Ordering::SeqCst) {
                return Err("已取消下载".into());
            }
            downloaded = downloaded.saturating_add(chunk.len() as u64);
            if downloaded > MAX_INSTALLER_BYTES {
                return Err("安装包大小超出安全上限".into());
            }
            hasher.update(&chunk);
            file.write_all(&chunk)
                .map_err(|e| format!("写入下载文件失败：{e}"))?;

            if last_emit.elapsed() >= Duration::from_millis(120) {
                last_emit = Instant::now();
                let pct = total
                    .filter(|&t| t > 0)
                    .map(|t| ((downloaded.saturating_mul(100)) / t).min(99) as u8)
                    .unwrap_or(0);
                on_progress(UpdateProgressEvent {
                    phase: "downloading".into(),
                    downloaded,
                    total,
                    percent: pct,
                    message: format!("正在下载 {}…", installer.name),
                });
            }
        }
        file.sync_all()
            .map_err(|e| format!("刷新下载文件失败：{e}"))?;

        if downloaded == 0 {
            return Err("下载的安装包为空".into());
        }
        if installer.size > 0 && downloaded != installer.size {
            return Err(format!(
                "安装包大小不符（已下载 {} 字节，预期 {} 字节）",
                downloaded, installer.size
            ));
        }

        on_progress(UpdateProgressEvent {
            phase: "verifying".into(),
            downloaded,
            total: Some(downloaded),
            percent: 100,
            message: "正在校验安装包 SHA-256…".into(),
        });

        let actual_sha = hex_lower(&hasher.finalize());
        if actual_sha != expected_sha {
            return Err("安装包 SHA-256 校验失败，已自动丢弃".into());
        }
        Ok(())
    }
    .await;

    if let Err(e) = dl_res {
        let _ = fs::remove_file(&part);
        return Err(e);
    }

    let _ = fs::remove_file(&dest);
    fs::rename(&part, &dest).map_err(|e| format!("保存安装包失败：{e}"))?;
    Ok((dest, target_ver))
}

// ---------------------------------------------------------------- HUD 状态与参数

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct HudStatus {
    pub from: String,
    pub to: String,
    pub progress: u8,
    pub step: String,
    #[serde(default)]
    pub done: bool,
    #[serde(default = "default_true")]
    pub ok: bool,
}

#[derive(Clone, Debug)]
pub struct HudLaunchArgs {
    pub status_path: PathBuf,
    pub from: String,
    pub to: String,
}

pub fn clean_ver(v: &str) -> String {
    v.trim().trim_start_matches('v').to_string()
}

pub fn parse_hud_args() -> Option<HudLaunchArgs> {
    parse_hud_args_from(&std::env::args().collect::<Vec<_>>())
}

fn parse_hud_args_from(args: &[String]) -> Option<HudLaunchArgs> {
    let get = |flag: &str| -> Option<String> {
        let idx = args.iter().position(|a| a == flag)?;
        args.get(idx + 1).cloned()
    };
    let status_path = PathBuf::from(get("--update-hud")?);
    let from = clean_ver(&get("--from").unwrap_or_default());
    let to = clean_ver(&get("--to").unwrap_or_default());
    Some(HudLaunchArgs {
        status_path,
        from,
        to,
    })
}

#[allow(dead_code)]
pub fn write_hud_status(
    path: &Path,
    from: &str,
    to: &str,
    progress: u8,
    step: impl Into<String>,
    done: bool,
    ok: bool,
) {
    if let Some(parent) = path.parent() {
        if fs::create_dir_all(parent).is_err() {
            return;
        }
    }
    let st = HudStatus {
        from: clean_ver(from),
        to: clean_ver(to),
        progress: progress.min(100),
        step: step.into(),
        done,
        ok,
    };
    let Ok(bytes) = serde_json::to_vec(&st) else {
        return;
    };
    let tmp = path.with_extension("json.tmp");
    if fs::write(&tmp, bytes).is_ok() {
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let _ = fs::set_permissions(&tmp, fs::Permissions::from_mode(0o644));
        }
        let _ = fs::rename(&tmp, path);
    }
}

pub fn read_hud_status(path: &Path, fallback_from: &str, fallback_to: &str) -> HudStatus {
    if let Ok(bytes) = fs::read(path) {
        if let Ok(mut st) = serde_json::from_slice::<HudStatus>(&bytes) {
            if st.from.is_empty() {
                st.from = clean_ver(fallback_from);
            }
            if st.to.is_empty() {
                st.to = clean_ver(fallback_to);
            }
            return st;
        }
    }
    HudStatus {
        from: clean_ver(fallback_from),
        to: clean_ver(fallback_to),
        progress: 5,
        step: "正在准备更新…".into(),
        done: false,
        ok: true,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mk_asset(name: &str) -> GitHubAsset {
        GitHubAsset {
            name: name.into(),
            browser_download_url: format!(
                "https://github.com/NyaToriStudio/NyaSubFusion/releases/download/v0.10.2/{name}"
            ),
            size: 1024,
        }
    }

    #[test]
    fn default_channel_follows_prerelease_state() {
        assert_eq!(
            UpdateChannel::default_for_version("0.10.1-beta.3"),
            UpdateChannel::Beta
        );
        assert_eq!(
            UpdateChannel::default_for_version("0.10.0"),
            UpdateChannel::Stable
        );
    }

    #[test]
    fn semver_ordering_and_beta_selection() {
        let v_beta2 = Version::parse("0.10.1-beta.2").unwrap();
        let v_beta10 = Version::parse("0.10.1-beta.10").unwrap();
        let v_stable = Version::parse("0.10.1").unwrap();
        assert!(is_newer(&v_beta10, "0.10.1-beta.2"));
        assert!(is_newer(&v_stable, "0.10.1-beta.10"));
        assert!(!is_newer(&v_beta2, "0.10.1-beta.2"));

        let list = vec![
            GitHubRelease {
                tag_name: "v0.10.1-beta.2".into(),
                body: None,
                published_at: None,
                html_url: "https://github.com/NyaToriStudio/NyaSubFusion/releases/tag/v0.10.1-beta.2".into(),
                draft: false,
                prerelease: true,
                assets: vec![],
            },
            GitHubRelease {
                tag_name: "v0.10.1-beta.10".into(),
                body: Some("notes".into()),
                published_at: None,
                html_url: "https://github.com/NyaToriStudio/NyaSubFusion/releases/tag/v0.10.1-beta.10".into(),
                draft: false,
                prerelease: true,
                assets: vec![],
            },
            GitHubRelease {
                tag_name: "v0.10.2-beta.1".into(),
                body: None,
                published_at: None,
                html_url: "https://github.com/NyaToriStudio/NyaSubFusion/releases/tag/v0.10.2-beta.1".into(),
                draft: true,
                prerelease: true,
                assets: vec![],
            },
            GitHubRelease {
                tag_name: "models-v1".into(),
                body: None,
                published_at: None,
                html_url: "https://github.com/NyaToriStudio/NyaSubFusion/releases/tag/models-v1".into(),
                draft: false,
                prerelease: false,
                assets: vec![],
            },
        ];
        let picked = select_latest_beta_release(list).unwrap();
        assert_eq!(picked.tag_name, "v0.10.1-beta.10");
    }

    #[test]
    fn atom_feed_fallback_parses_beta_and_ignores_untrusted_or_non_semver() {
        let xml = r#"<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom">
  <entry>
    <updated>2026-12-26T19:15:13Z</updated>
    <link rel="alternate" type="text/html" href="https://github.com/NyaToriStudio/NyaSubFusion/releases/tag/v0.10.1-beta.10"/>
    <title>NyaSubFusion v0.10.1-beta.10</title>
    <content type="html">&lt;p&gt;更新内容&lt;/p&gt;&lt;ul&gt;&lt;li&gt;修复 &amp;amp; 优化&lt;/li&gt;&lt;/ul&gt;</content>
  </entry>
  <entry>
    <updated>2026-12-23T15:25:27Z</updated>
    <link rel="alternate" type="text/html" href="https://github.com/NyaToriStudio/NyaSubFusion/releases/tag/v0.10.1-beta.9"/>
  </entry>
  <entry>
    <link rel="alternate" type="text/html" href="https://evil.example.com/NyaToriStudio/NyaSubFusion/releases/tag/v9.9.9"/>
  </entry>
  <entry>
    <link rel="alternate" type="text/html" href="https://github.com/NyaToriStudio/NyaSubFusion/releases/tag/models-v1"/>
  </entry>
</feed>"#;
        let list = releases_from_atom_feed("NyaToriStudio/NyaSubFusion", xml);
        assert_eq!(list.len(), 2);
        let picked = select_latest_beta_release(list).unwrap();
        assert_eq!(picked.tag_name, "v0.10.1-beta.10");
        assert!(picked.prerelease);
        assert_eq!(picked.published_at.as_deref(), Some("2026-12-26T19:15:13Z"));
        let notes = picked.body.unwrap_or_default();
        assert!(notes.contains("更新内容") && notes.contains("- 修复 & 优化"));
    }

    #[test]
    fn platform_asset_selection_matches_release_workflow() {
        let assets = vec![
            mk_asset("NyaSubFusion_0.10.2_windows_x64-setup.exe"),
            mk_asset("NyaSubFusion_0.10.2_macos_arm64.dmg"),
            mk_asset("SHA256SUMS"),
        ];
        assert_eq!(
            select_platform_installer(&assets, "windows", "x86_64")
                .unwrap()
                .name,
            "NyaSubFusion_0.10.2_windows_x64-setup.exe"
        );
        assert_eq!(
            select_platform_installer(&assets, "macos", "aarch64")
                .unwrap()
                .name,
            "NyaSubFusion_0.10.2_macos_arm64.dmg"
        );
        assert!(select_platform_installer(&assets, "linux", "x86_64").is_none());
    }

    #[test]
    fn checksum_parsing_handles_standard_and_binary_prefixes() {
        let h1 = "a".repeat(64);
        let h2 = "0123456789ABCDEF".repeat(4);
        let text = format!(
            "{h1}  NyaSubFusion_0.10.2_macos_arm64.dmg\r\n{h2} *NyaSubFusion_0.10.2_windows_x64-setup.exe\n"
        );
        assert_eq!(
            checksum_for_file(&text, "NyaSubFusion_0.10.2_macos_arm64.dmg"),
            Some(h1)
        );
        assert_eq!(
            checksum_for_file(&text, "NyaSubFusion_0.10.2_windows_x64-setup.exe"),
            Some(h2.to_ascii_lowercase())
        );
        assert_eq!(checksum_for_file(&text, "missing.dmg"), None);
        assert_eq!(checksum_file_names(&text).len(), 2);
    }

    #[test]
    fn hud_args_and_status_round_trip() {
        let parsed = parse_hud_args_from(&[
            "nyasubfusion-update-hud".into(),
            "--update-hud".into(),
            "/tmp/status.json".into(),
            "--from".into(),
            "v0.10.1-beta.3".into(),
            "--to".into(),
            "v0.10.2".into(),
        ])
        .unwrap();
        assert_eq!(parsed.status_path, PathBuf::from("/tmp/status.json"));
        assert_eq!(parsed.from, "0.10.1-beta.3");
        assert_eq!(parsed.to, "0.10.2");

        let tmp = tempfile::tempdir().unwrap();
        let st_file = tmp.path().join("update-status.json");
        write_hud_status(
            &st_file,
            "0.10.1-beta.3",
            "0.10.2",
            64,
            "正在准备新版本应用…",
            false,
            true,
        );
        let st = read_hud_status(&st_file, "0.10.1-beta.3", "0.10.2");
        assert_eq!(st.progress, 64);
        assert_eq!(st.step, "正在准备新版本应用…");
        assert!(!st.done && st.ok);
    }
}
