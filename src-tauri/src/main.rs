#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::fs::{self, File};
use std::io::{BufRead, BufReader, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};
use tauri::{async_runtime, Env, State, Window};

#[derive(Default, Clone)]
struct Paths {
    project_root: PathBuf,
    data_root: PathBuf,
    active_generation_pid: Arc<Mutex<Option<u32>>>,
    cancel_generation_requested: Arc<AtomicBool>,
}

#[derive(Serialize)]
struct MapInfo {
    path: String,
    filename: String,
    modified: i64,
    prompt: Option<String>,
}

#[derive(Serialize)]
struct GenerateResult {
    output_path: String,
    log_path: String,
}

#[derive(Debug, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
struct GenSettings {
    steps: Option<u32>,
    width: Option<u32>,
    height: Option<u32>,
    guidance: Option<f32>,
    scheduler: Option<String>,
    upscale: Option<String>,
    seam_inpaint: Option<bool>,
    model_path: Option<String>,
    base_model: Option<String>,
    vae_model: Option<String>,
}

fn discover_root() -> Result<PathBuf, String> {
    let cwd = std::env::current_dir().map_err(|e| format!("Failed to resolve current dir: {e}"))?;
    for ancestor in cwd.ancestors() {
        if ancestor.join("generate_equirect.py").exists() {
            return Ok(ancestor.to_path_buf());
        }
    }
    Err("Could not find project root (generate_equirect.py not found in ancestors)".into())
}

fn output_dir(root: &Path) -> Result<PathBuf, String> {
    let mut dir = root.to_path_buf();
    dir.push("output");
    fs::create_dir_all(&dir).map_err(|e| format!("Failed to create output dir: {e}"))?;
    Ok(dir)
}

fn logs_dir(root: &Path) -> Result<PathBuf, String> {
    let mut dir = root.to_path_buf();
    dir.push("logs");
    fs::create_dir_all(&dir).map_err(|e| format!("Failed to create logs dir: {e}"))?;
    Ok(dir)
}

fn script_path(root: &Path) -> Result<PathBuf, String> {
    let candidate = root.join("generate_equirect.py");
    if candidate.exists() {
        return Ok(candidate);
    }
    Err("generate_equirect.py not found".to_string())
}

/// Pick the Python binary to run: prefer project-local venv to ensure deps are present.
fn python_binary(root: &Path) -> PathBuf {
    let venv_py = root.join(".venv").join("bin").join("python");
    if venv_py.exists() {
        return venv_py;
    }
    PathBuf::from("python3")
}

fn unix_timestamp_millis() -> u128 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_millis())
        .unwrap_or(0)
}

fn env_truthy(name: &str) -> bool {
    std::env::var(name)
        .map(|value| {
            matches!(
                value.trim().to_ascii_lowercase().as_str(),
                "1" | "true" | "yes" | "on"
            )
        })
        .unwrap_or(false)
}

const PROMPT_ENRICHMENT_SUFFIX: &str = ", equirectangular 360 view";

fn enrich_prompt(prompt: &str) -> String {
    let prompt = prompt.trim();
    if prompt.ends_with(PROMPT_ENRICHMENT_SUFFIX) {
        prompt.to_string()
    } else {
        format!("{prompt}{PROMPT_ENRICHMENT_SUFFIX}")
    }
}

fn log_slug(prompt: &str) -> String {
    let mut slug = String::new();
    let mut last_was_separator = false;

    for ch in prompt.chars().flat_map(char::to_lowercase) {
        if ch.is_ascii_alphanumeric() {
            slug.push(ch);
            last_was_separator = false;
        } else if !last_was_separator && !slug.is_empty() {
            slug.push('_');
            last_was_separator = true;
        }

        if slug.len() >= 64 {
            break;
        }
    }

    while slug.ends_with('_') {
        slug.pop();
    }

    if slug.is_empty() {
        "generation".to_string()
    } else {
        slug
    }
}

fn generation_log_path(root: &Path, prompt: &str) -> Result<PathBuf, String> {
    let dir = logs_dir(root)?;
    let timestamp = unix_timestamp_millis();
    let slug = log_slug(prompt);
    let mut index = 0;

    loop {
        let filename = if index == 0 {
            format!("{timestamp}-{slug}.log")
        } else {
            format!("{timestamp}-{slug}-{index}.log")
        };
        let path = dir.join(filename);
        if !path.exists() {
            return Ok(path);
        }
        index += 1;
    }
}

fn seed_output_dir(resource_root: &Path, data_root: &Path) -> Result<(), String> {
    let source_dir = resource_root.join("output");
    if !source_dir.exists() {
        return Ok(());
    }

    let dest_dir = output_dir(data_root)?;
    for entry in fs::read_dir(&source_dir).map_err(|e| format!("Failed to read bundled output dir: {e}"))? {
        let entry = entry.map_err(|e| format!("Failed to read bundled output entry: {e}"))?;
        let path = entry.path();
        if path
            .extension()
            .and_then(|s| s.to_str())
            .map(|s| s.eq_ignore_ascii_case("png"))
            != Some(true)
        {
            continue;
        }
        let filename = path
            .file_name()
            .ok_or_else(|| "Bundled output entry has no filename".to_string())?;
        let dest = dest_dir.join(filename);
        if !dest.exists() {
            fs::copy(&path, &dest).map_err(|e| format!("Failed to seed bundled map: {e}"))?;
        }
    }
    Ok(())
}

fn write_log_line(log_file: &mut File, line: impl AsRef<str>) {
    let _ = writeln!(log_file, "{}", line.as_ref());
    let _ = log_file.flush();
}

fn decode_latin1(bytes: &[u8]) -> String {
    bytes.iter().map(|&byte| byte as char).collect()
}

fn prompt_from_png_text_chunk(chunk_type: &[u8; 4], data: &[u8]) -> Option<String> {
    match chunk_type {
        b"tEXt" => {
            let separator = data.iter().position(|&byte| byte == 0)?;
            let key = decode_latin1(&data[..separator]);
            if !key.eq_ignore_ascii_case("prompt") {
                return None;
            }
            Some(decode_latin1(&data[separator + 1..]))
        }
        b"iTXt" => {
            let keyword_end = data.iter().position(|&byte| byte == 0)?;
            let key = decode_latin1(&data[..keyword_end]);
            if !key.eq_ignore_ascii_case("prompt") {
                return None;
            }

            let compression_flag_index = keyword_end + 1;
            let compression_method_index = compression_flag_index + 1;
            let after_compression = compression_method_index + 1;
            if data.len() < after_compression || data[compression_flag_index] != 0 {
                return None;
            }

            let rest = &data[after_compression..];
            let language_end = rest.iter().position(|&byte| byte == 0)?;
            let translated_keyword_start = language_end + 1;
            let translated_keyword_end = rest[translated_keyword_start..]
                .iter()
                .position(|&byte| byte == 0)?
                + translated_keyword_start;
            let text_start = translated_keyword_end + 1;
            let text = &rest[text_start..];
            match String::from_utf8(text.to_vec()) {
                Ok(value) => Some(value),
                Err(_) => Some(String::from_utf8_lossy(text).to_string()),
            }
        }
        _ => None,
    }
}

fn read_png_prompt(path: &Path) -> Option<String> {
    let mut file = File::open(path).ok()?;
    let mut signature = [0_u8; 8];
    file.read_exact(&mut signature).ok()?;
    if signature != [137, 80, 78, 71, 13, 10, 26, 10] {
        return None;
    }

    loop {
        let mut length_buf = [0_u8; 4];
        if file.read_exact(&mut length_buf).is_err() {
            break;
        }

        let length = u32::from_be_bytes(length_buf) as usize;
        let mut chunk_type = [0_u8; 4];
        file.read_exact(&mut chunk_type).ok()?;

        if &chunk_type == b"tEXt" || &chunk_type == b"iTXt" {
            let mut data = vec![0_u8; length];
            file.read_exact(&mut data).ok()?;
            if let Some(prompt) = prompt_from_png_text_chunk(&chunk_type, &data) {
                return Some(prompt);
            }
            file.seek(SeekFrom::Current(4)).ok()?;
        } else {
            file.seek(SeekFrom::Current(length as i64 + 4)).ok()?;
        }

        if &chunk_type == b"IEND" {
            break;
        }
    }

    None
}

#[tauri::command]
fn list_maps(state: State<Paths>) -> Result<Vec<MapInfo>, String> {
    let dir = output_dir(&state.data_root)?;
    let mut maps = Vec::new();
    if !dir.exists() {
        return Ok(maps);
    }
    for entry in fs::read_dir(&dir).map_err(|e| format!("Failed to read output dir: {e}"))? {
        let entry = entry.map_err(|e| format!("Failed to read entry: {e}"))?;
        let path = entry.path();
        if path
            .extension()
            .and_then(|s| s.to_str())
            .map(|s| s.eq_ignore_ascii_case("png"))
            != Some(true)
        {
            continue;
        }
        let metadata = entry
            .metadata()
            .map_err(|e| format!("Metadata error: {e}"))?;
        let modified = metadata
            .modified()
            .map(|m| {
                m.duration_since(std::time::UNIX_EPOCH)
                    .map(|d| d.as_secs() as i64)
                    .unwrap_or(0)
            })
            .unwrap_or(0);
        let filename = path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or_default()
            .to_string();
        maps.push(MapInfo {
            path: path.to_string_lossy().to_string(),
            filename,
            modified,
            prompt: read_png_prompt(&path),
        });
    }
    maps.sort_by(|a, b| b.modified.cmp(&a.modified));
    Ok(maps)
}

#[tauri::command]
fn delete_map(path: String, state: State<Paths>) -> Result<(), String> {
    let dir = output_dir(&state.data_root)?
        .canonicalize()
        .map_err(|e| format!("Failed to resolve output dir: {e}"))?;
    let candidate = PathBuf::from(path);
    let resolved = candidate
        .canonicalize()
        .map_err(|e| format!("Failed to resolve map path: {e}"))?;

    if !resolved.starts_with(&dir) {
        return Err("Refusing to delete a file outside the output directory".to_string());
    }
    if resolved
        .extension()
        .and_then(|s| s.to_str())
        .map(|s| s.eq_ignore_ascii_case("png"))
        != Some(true)
    {
        return Err("Only PNG maps can be deleted".to_string());
    }

    fs::remove_file(&resolved).map_err(|e| format!("Failed to delete map: {e}"))
}

fn terminate_process(pid: u32) -> Result<(), String> {
    #[cfg(target_family = "unix")]
    {
        Command::new("kill")
            .arg("-TERM")
            .arg(pid.to_string())
            .status()
            .map_err(|e| format!("Failed to request cancellation: {e}"))?;
        Ok(())
    }

    #[cfg(target_family = "windows")]
    {
        Command::new("taskkill")
            .args(["/PID", &pid.to_string(), "/T", "/F"])
            .status()
            .map_err(|e| format!("Failed to request cancellation: {e}"))?;
        Ok(())
    }
}

#[tauri::command]
fn cancel_generation(state: State<Paths>) -> Result<(), String> {
    state
        .cancel_generation_requested
        .store(true, Ordering::SeqCst);
    let pid = *state
        .active_generation_pid
        .lock()
        .map_err(|_| "Failed to read active generation state".to_string())?;

    match pid {
        Some(0) => Ok(()),
        Some(pid) => terminate_process(pid),
        None => Err("No generation is running".to_string()),
    }
}

#[tauri::command]
async fn generate_map(
    window: Window,
    prompt: String,
    settings: Option<GenSettings>,
    state: State<'_, Paths>,
) -> Result<GenerateResult, String> {
    let user_prompt = prompt.trim().to_string();
    if user_prompt.is_empty() {
        return Err("Prompt must not be empty".into());
    }

    let prompt_clone = enrich_prompt(&user_prompt);
    let root = state.project_root.clone();
    let data_root = state.data_root.clone();
    let cfg = settings.unwrap_or_default();
    let steps = cfg.steps.unwrap_or(25);
    let width = cfg.width.unwrap_or(1536);
    let height = cfg.height.unwrap_or(768);
    let guidance = cfg.guidance.unwrap_or(6.5);
    let scheduler = cfg.scheduler.unwrap_or_else(|| "dpmsolver-sde".to_string());
    let upscale = cfg.upscale.unwrap_or_else(|| "none".to_string());
    let seam_inpaint = cfg.seam_inpaint.unwrap_or(false);
    let local_model_path = root.join("models").join("sdxl360Diffusion_v10.safetensors");
    let model_path = cfg.model_path.unwrap_or_else(|| {
        if local_model_path.exists() {
            local_model_path.to_string_lossy().to_string()
        } else {
            "ProGamerGov/sdxl-360-diffusion".to_string()
        }
    });
    let base_model = cfg
        .base_model
        .unwrap_or_else(|| "stabilityai/stable-diffusion-xl-base-1.0".to_string());
    let vae_model = cfg
        .vae_model
        .unwrap_or_else(|| "madebyollin/sdxl-vae-fp16-fix".to_string());
    let allow_downloads = env_truthy("SKYMAP_ALLOW_DOWNLOADS");
    let active_generation_pid = state.active_generation_pid.clone();
    let cancel_generation_requested = state.cancel_generation_requested.clone();
    let window = window.clone();

    {
        let mut active = active_generation_pid
            .lock()
            .map_err(|_| "Failed to update active generation state".to_string())?;
        if active.is_some() {
            return Err("Generation is already running".to_string());
        }
        *active = Some(0);
        cancel_generation_requested.store(false, Ordering::SeqCst);
    }

    async_runtime::spawn_blocking(move || {
        let result = (|| {
            let out_dir = output_dir(&data_root)?;
            let script = script_path(&root)?;
            let python = python_binary(&root);
            let log_path = generation_log_path(&data_root, &prompt_clone)?;
            let log_path_display = log_path.to_string_lossy().to_string();
            let mut log_file = File::create(&log_path)
                .map_err(|e| format!("Failed to create generation log: {e}"))?;

            let mut args = vec![
                script.to_string_lossy().to_string(),
                "--prompt".to_string(),
                prompt_clone.clone(),
                "--output-dir".to_string(),
                out_dir.to_string_lossy().to_string(),
                "--work-dir".to_string(),
                data_root.to_string_lossy().to_string(),
                "--upscale".to_string(),
                upscale,
                "--steps".to_string(),
                steps.to_string(),
                "--guidance".to_string(),
                guidance.to_string(),
                "--width".to_string(),
                width.to_string(),
                "--height".to_string(),
                height.to_string(),
                "--scheduler".to_string(),
                scheduler,
                "--model-path".to_string(),
                model_path,
                "--base-model".to_string(),
                base_model,
                "--vae-model".to_string(),
                vae_model,
            ];

            if seam_inpaint {
                args.push("--seam-inpaint".to_string());
            }

            write_log_line(&mut log_file, "SkymapGen generation log");
            write_log_line(
                &mut log_file,
                format!("started_unix_ms: {}", unix_timestamp_millis()),
            );
            write_log_line(&mut log_file, format!("cwd: {}", root.to_string_lossy()));
            write_log_line(&mut log_file, format!("log_path: {log_path_display}"));
            write_log_line(&mut log_file, format!("user_prompt: {user_prompt}"));
            write_log_line(&mut log_file, format!("prompt: {prompt_clone}"));
            write_log_line(&mut log_file, format!("steps: {steps}"));
            write_log_line(&mut log_file, format!("guidance: {guidance}"));
            write_log_line(&mut log_file, format!("size: {width}x{height}"));
            write_log_line(&mut log_file, format!("seam_inpaint: {seam_inpaint}"));
            write_log_line(&mut log_file, "command:");
            write_log_line(
                &mut log_file,
                format!("  program: {}", python.to_string_lossy()),
            );
            if allow_downloads {
                write_log_line(&mut log_file, "  env: PYTHONUNBUFFERED=1 SKYMAP_ALLOW_DOWNLOADS=1");
            } else {
                write_log_line(
                    &mut log_file,
                    "  env: PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 DIFFUSERS_OFFLINE=1",
                );
            }
            for arg in &args {
                write_log_line(&mut log_file, format!("  arg: {arg}"));
            }
            write_log_line(&mut log_file, "");

            let mut cmd = Command::new(&python);
            cmd.current_dir(&root)
                .env("PYTHONUNBUFFERED", "1")
                .stdout(Stdio::piped())
                .stderr(Stdio::piped());
            if allow_downloads {
                cmd.env("SKYMAP_ALLOW_DOWNLOADS", "1");
            } else {
                cmd.env("HF_HUB_OFFLINE", "1")
                    .env("TRANSFORMERS_OFFLINE", "1")
                    .env("DIFFUSERS_OFFLINE", "1");
            }
            for arg in &args {
                cmd.arg(arg);
            }

            let mut child = match cmd.spawn() {
                Ok(child) => child,
                Err(e) => {
                    write_log_line(&mut log_file, format!("result: spawn_failed: {e}"));
                    return Err(format!(
                        "Failed to start generator. Log: {log_path_display}\n{e}"
                    ));
                }
            };
            write_log_line(&mut log_file, format!("pid: {}", child.id()));
            write_log_line(&mut log_file, "");
            write_log_line(&mut log_file, "stdout:");

            {
                let mut active = active_generation_pid
                    .lock()
                    .map_err(|_| "Failed to update active generation state".to_string())?;
                *active = Some(child.id());
            }

            if cancel_generation_requested.load(Ordering::SeqCst) {
                let _ = child.kill();
            }

            let stdout = child
                .stdout
                .take()
                .ok_or_else(|| "Failed to capture generator stdout".to_string())?;
            let stderr = child
                .stderr
                .take()
                .ok_or_else(|| "Failed to capture generator stderr".to_string())?;

            // Consume stderr in a side thread to avoid blocking.
            let mut stderr_reader = BufReader::new(stderr);
            let stderr_handle = std::thread::spawn(move || {
                let mut buf = String::new();
                let _ = stderr_reader.read_to_string(&mut buf);
                buf
            });

            let mut last_path: Option<String> = None;
            let mut reader = BufReader::new(stdout);
            let mut line = String::new();
            while reader
                .read_line(&mut line)
                .map_err(|e| format!("Failed to read generator output: {e}"))?
                > 0
            {
                let trimmed = line.trim_end().to_string();
                write_log_line(&mut log_file, format!("  {trimmed}"));
                if let Some(json_str) = trimmed.strip_prefix("PROGRESS ") {
                    if let Ok(val) = serde_json::from_str::<Value>(json_str) {
                        let _ = window.emit("gen-progress", val);
                    }
                } else if !trimmed.is_empty() {
                    last_path = Some(trimmed.clone());
                }
                line.clear();
            }

            let status = child
                .wait()
                .map_err(|e| format!("Failed to wait for generator: {e}"))?;
            let stderr_output = stderr_handle.join().unwrap_or_default();
            write_log_line(&mut log_file, "");
            write_log_line(&mut log_file, "stderr:");
            for line in stderr_output.lines() {
                write_log_line(&mut log_file, format!("  {line}"));
            }
            write_log_line(&mut log_file, "");
            write_log_line(&mut log_file, format!("exit_status: {status}"));

            if cancel_generation_requested.load(Ordering::SeqCst) {
                write_log_line(&mut log_file, "result: cancelled");
                return Err(format!("Generation cancelled. Log: {log_path_display}"));
            }

            if !status.success() {
                write_log_line(&mut log_file, "result: failed");
                return Err(format!(
                    "Generator failed. Log: {log_path_display}\n{stderr_output}"
                ));
            }

            let path_line = match last_path {
                Some(path) => path,
                None => {
                    write_log_line(&mut log_file, "result: missing_output_path");
                    return Err(format!(
                        "Generator did not return a path. Log: {log_path_display}"
                    ));
                }
            };
            let path = PathBuf::from(path_line.trim());
            let resolved = if path.is_absolute() {
                path
            } else {
                out_dir.join(path)
            };
            write_log_line(&mut log_file, "result: success");
            write_log_line(
                &mut log_file,
                format!("output_path: {}", resolved.to_string_lossy()),
            );
            Ok(GenerateResult {
                output_path: resolved.to_string_lossy().to_string(),
                log_path: log_path_display,
            })
        })();

        if let Ok(mut active) = active_generation_pid.lock() {
            *active = None;
        }
        cancel_generation_requested.store(false, Ordering::SeqCst);

        result
    })
    .await
    .map_err(|e| format!("Generation task failed to join: {e}"))?
}

fn main() {
    let context = tauri::generate_context!();
    let env = Env::default();
    // Try to locate the project root by walking up from cwd; if missing, fall back to Tauri resource dir.
    let root = discover_root()
        .or_else(|_| {
            let resource_dir = tauri::api::path::resource_dir(context.package_info(), &env)
                .ok_or_else(|| "Could not locate project root or resource dir".to_string())?;
            for candidate in [resource_dir.join("_up_"), resource_dir.clone()] {
                if candidate.join("generate_equirect.py").exists() {
                    return Ok::<PathBuf, String>(candidate);
                }
            }
            Ok::<PathBuf, String>(resource_dir)
        })
        .unwrap_or_else(|_| PathBuf::from("."));
    let data_root = if root.join("src-tauri").exists() {
        root.clone()
    } else {
        tauri::api::path::app_data_dir(context.config()).unwrap_or_else(|| root.clone())
    };
    if let Err(e) = seed_output_dir(&root, &data_root) {
        eprintln!("Failed to seed bundled maps: {e}");
    }

    let state = Paths {
        project_root: root,
        data_root,
        ..Default::default()
    };
    tauri::Builder::default()
        .manage(state)
        .invoke_handler(tauri::generate_handler![
            list_maps,
            delete_map,
            cancel_generation,
            generate_map
        ])
        .run(context)
        .expect("error while running tauri application");
}
