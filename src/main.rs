//! Standalone daemon binary for `jero-kv-cache`: Context memory holder for the `SpacemiT` K3 platform.
//!
//! Enforces operator memory lock bounds (ADR-037), holds isolated per-model shared-memory
//! arenas (ADR-042, ADR-043), and passes arena file descriptors via `SCM_RIGHTS` over UDS.

use std::env;
use std::fs;
use std::os::unix::net::UnixStream;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::Arc;

use jero_core::ipc::shm::DEFAULT_LIMIT_MEMLOCK_BYTES;
use jero_kv_cache::holder::KvHolder;
use jero_kv_cache::server::{KvServer, SocketFileGuard, default_socket_path};
use mu_ci_isolation::{DaemonSandboxSpec, MAX_K3_MEMLOCK_KB, apply_daemon_self_sandbox};

const ENV_ENFORCE_LANDLOCK: &str = "JERO_KV_CACHE_ENFORCE_LANDLOCK";

fn resolve_enforce_landlock() -> bool {
    match env::var(ENV_ENFORCE_LANDLOCK) {
        Ok(val) => !matches!(
            val.trim().to_ascii_lowercase().as_str(),
            "0" | "false" | "no" | "off"
        ),
        Err(_) => cfg!(target_os = "linux"),
    }
}

fn bounded_memlock_limit_kb(ceiling_kb: u64) -> u64 {
    #[cfg(target_os = "linux")]
    {
        let mut rlim = libc::rlimit {
            rlim_cur: 0,
            rlim_max: 0,
        };
        // SAFETY: `getrlimit` writes to a valid stack-allocated `libc::rlimit`.
        let rc = unsafe { libc::getrlimit(libc::RLIMIT_MEMLOCK, &mut rlim) };
        if rc == 0 && rlim.rlim_max != libc::RLIM_INFINITY {
            let hard_kb = u64::from(rlim.rlim_max) / 1024;
            if hard_kb > 0 {
                return ceiling_kb.min(hard_kb);
            }
        }
    }
    ceiling_kb
}

fn resolve_absolute_path(path: &Path) -> Option<PathBuf> {
    if path.is_absolute() {
        Some(path.to_path_buf())
    } else {
        env::current_dir().ok().map(|cwd| cwd.join(path))
    }
}

fn build_daemon_sandbox_spec(config: &KvConfig) -> DaemonSandboxSpec {
    let read_paths = vec![
        PathBuf::from("/proc/meminfo"),
        PathBuf::from("/proc/self"),
        PathBuf::from("/usr"),
        PathBuf::from("/lib"),
        PathBuf::from("/lib64"),
        PathBuf::from("/dev/null"),
        PathBuf::from("/dev/urandom"),
    ];

    let mut write_paths = vec![
        PathBuf::from("/run/jero-runner"),
        PathBuf::from("/run/k3"),
        PathBuf::from("/tmp"),
    ];
    let tmp = env::temp_dir();
    if tmp.is_absolute() && !write_paths.iter().any(|p| p == &tmp) {
        write_paths.push(tmp);
    }
    if let Some(abs_sock) = resolve_absolute_path(&config.socket_path)
        && let Some(parent) = abs_sock.parent()
        && !parent.as_os_str().is_empty()
        && !write_paths.iter().any(|p| p == parent)
    {
        write_paths.push(parent.to_path_buf());
    }

    let requested_kb = (config.max_memory_bytes / 1024).clamp(1, MAX_K3_MEMLOCK_KB);

    DaemonSandboxSpec {
        service_name: "jero-kv-cache".to_owned(),
        memlock_limit_kb: bounded_memlock_limit_kb(requested_kb),
        enforce_landlock: resolve_enforce_landlock(),
        set_no_new_privs: true,
        require_selinux: false,
        require_apparmor: false,
        read_paths,
        write_paths,
        exec_paths: Vec::new(),
        bind_tcp_ports: Vec::new(),
        connect_tcp_ports: Vec::new(),
        scope_abstract_unix: false,
        scope_signal: false,
    }
}

/// Command line configuration for `jero-kv-cache`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KvConfig {
    /// Path to the Unix Domain Socket listener.
    pub socket_path: PathBuf,
    /// Maximum lockable memory bytes for the holder (operator ceiling).
    pub max_memory_bytes: u64,
    /// Verbose diagnostic output flag.
    pub verbose: bool,
}

impl Default for KvConfig {
    fn default() -> Self {
        Self {
            socket_path: default_socket_path(),
            max_memory_bytes: DEFAULT_LIMIT_MEMLOCK_BYTES, // 28 GiB
            verbose: false,
        }
    }
}

impl KvConfig {
    /// Parses CLI arguments from an iterator of strings.
    ///
    /// # Errors
    /// Returns `Err` with a diagnostic message if arguments are malformed or missing required values.
    pub fn parse_args<I>(mut args: I) -> Result<Option<Self>, String>
    where
        I: Iterator<Item = String>,
    {
        let mut config = Self::default();

        // Skip binary name if present
        let _ = args.next();

        while let Some(arg) = args.next() {
            match arg.as_str() {
                "--help" | "-h" => {
                    print_usage();
                    return Ok(None);
                }
                "--version" | "-V" => {
                    println!("jero-kv-cache {}", env!("CARGO_PKG_VERSION"));
                    return Ok(None);
                }
                "--socket" => {
                    let path = args
                        .next()
                        .ok_or_else(|| "--socket requires a file path".to_owned())?;
                    if path.trim().is_empty() {
                        return Err("--socket requires a non-empty file path".to_owned());
                    }
                    config.socket_path = PathBuf::from(path);
                }
                "--max-memory-bytes" => {
                    let val = args
                        .next()
                        .ok_or_else(|| "--max-memory-bytes requires a byte count".to_owned())?;
                    let bytes = parse_memory_bytes(&val)
                        .map_err(|e| format!("invalid --max-memory-bytes '{val}': {e}"))?;
                    if bytes == 0 {
                        return Err("--max-memory-bytes must be greater than 0".to_owned());
                    }
                    config.max_memory_bytes = bytes;
                }
                "--verbose" => {
                    config.verbose = true;
                }
                unknown => {
                    return Err(format!("unknown option '{unknown}'"));
                }
            }
        }

        Ok(Some(config))
    }
}

/// Parses byte strings supporting raw integers or unit suffixes (`GiB`, `GB`, `MiB`, `MB`, etc.).
fn parse_memory_bytes(s: &str) -> Result<u64, String> {
    let s = s.trim();
    if s.is_empty() {
        return Err("empty byte string".to_owned());
    }

    if let Ok(bytes) = s.parse::<u64>() {
        return Ok(bytes);
    }

    let s_upper = s.to_ascii_uppercase();
    let (num_str, multiplier) = if let Some(n) = s_upper.strip_suffix("GIB") {
        (n, 1024 * 1024 * 1024_u64)
    } else if let Some(n) = s_upper.strip_suffix("GB") {
        (n, 1_000_000_000_u64)
    } else if let Some(n) = s_upper.strip_suffix('G') {
        (n, 1024 * 1024 * 1024_u64)
    } else if let Some(n) = s_upper.strip_suffix("MIB") {
        (n, 1024 * 1024_u64)
    } else if let Some(n) = s_upper.strip_suffix("MB") {
        (n, 1_000_000_u64)
    } else if let Some(n) = s_upper.strip_suffix('M') {
        (n, 1024 * 1024_u64)
    } else if let Some(n) = s_upper.strip_suffix("KIB") {
        (n, 1024_u64)
    } else if let Some(n) = s_upper.strip_suffix("KB") {
        (n, 1000_u64)
    } else if let Some(n) = s_upper.strip_suffix('K') {
        (n, 1024_u64)
    } else {
        return Err("expected integer or suffix (e.g. 28GiB, 1024MiB)".to_owned());
    };

    let num = num_str
        .trim()
        .parse::<u64>()
        .map_err(|_| format!("cannot parse number '{num_str}'"))?;
    num.checked_mul(multiplier)
        .ok_or_else(|| "byte calculation overflowed u64".to_owned())
}

fn print_usage() {
    println!(
        r"jero-kv-cache: Context memory holder daemon for the SpacemiT K3 platform.

USAGE:
    jero-kv-cache [OPTIONS]

OPTIONS:
    --socket <path>              Path to Unix Domain Socket [default: /run/jero-runner/kv.sock or $JERO_KV_SOCKET]
    --max-memory-bytes <bytes>   Maximum memory ceiling in bytes [default: 28 GiB]
    --verbose                    Enable verbose diagnostic output
    -h, --help                   Print help information
    -V, --version                Print version information

EXIT CODES:
    0    Graceful shutdown or successful query (--help, --version)
    1    Runtime error (socket binding failure, active daemon conflict)
    2    Invalid command line arguments
"
    );
}

#[allow(clippy::too_many_lines)]
#[tokio::main]
async fn main() -> ExitCode {
    let args = env::args();
    let config = match KvConfig::parse_args(args) {
        Ok(Some(cfg)) => cfg,
        Ok(None) => return ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("[error] {err}");
            eprintln!("Run 'jero-kv-cache --help' for usage instructions.");
            return ExitCode::from(2);
        }
    };

    if config.verbose {
        eprintln!(
            "[jero-kv-cache] starting daemon (socket: {}, max_memory: {} bytes / {} GiB)",
            config.socket_path.display(),
            config.max_memory_bytes,
            config.max_memory_bytes / (1024 * 1024 * 1024)
        );
    }

    // Register OS termination signal handlers
    let mut sigint = match tokio::signal::unix::signal(tokio::signal::unix::SignalKind::interrupt())
    {
        Ok(s) => s,
        Err(e) => {
            eprintln!("[error] failed to register SIGINT handler: {e}");
            return ExitCode::from(1);
        }
    };

    let mut sigterm = match tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
    {
        Ok(s) => s,
        Err(e) => {
            eprintln!("[error] failed to register SIGTERM handler: {e}");
            return ExitCode::from(1);
        }
    };

    // Stale socket detection and clean startup
    if config.socket_path.exists() {
        if UnixStream::connect(&config.socket_path).is_ok() {
            eprintln!(
                "[error] another jero-kv-cache daemon is already running on {}",
                config.socket_path.display()
            );
            return ExitCode::from(1);
        }
        if config.verbose {
            eprintln!(
                "[jero-kv-cache] removing stale socket: {}",
                config.socket_path.display()
            );
        }
        let _ = fs::remove_file(&config.socket_path);
    }

    // Ensure parent directory exists
    if let Some(parent) = config.socket_path.parent() {
        if !parent.as_os_str().is_empty() && !parent.exists() {
            if let Err(e) = fs::create_dir_all(parent) {
                eprintln!(
                    "[error] failed to create socket parent dir {}: {e}",
                    parent.display()
                );
                return ExitCode::from(1);
            }
        }
    }

    let socket_guard = SocketFileGuard::new(config.socket_path.clone());

    let holder = KvHolder::with_memlock_ceiling(config.max_memory_bytes);
    let server = match KvServer::bind(&config.socket_path, holder) {
        Ok(s) => Arc::new(s),
        Err(e) => {
            eprintln!(
                "[error] failed to bind socket {}: {e}",
                config.socket_path.display()
            );
            return ExitCode::from(1);
        }
    };

    // Apply startup Landlock self-sandbox & bounded RLIMIT_MEMLOCK after binding UDS socket
    let sandbox_spec = build_daemon_sandbox_spec(&config);
    match apply_daemon_self_sandbox(&sandbox_spec) {
        Ok(report) => {
            if config.verbose {
                eprintln!(
                    "[jero-kv-cache] self-sandbox active: memlock_bytes={}, no_new_privs={}, landlock={:?}",
                    report.memlock_bytes, report.no_new_privs, report.landlock
                );
            }
        }
        Err(e) => {
            eprintln!("[error] failed to apply startup self-sandbox: {e}");
            return ExitCode::from(1);
        }
    }

    let shutdown_handle = server.shutdown_handle();
    let server_task_server = Arc::clone(&server);
    let server_task = tokio::spawn(async move { server_task_server.run().await });

    if config.verbose {
        eprintln!(
            "[jero-kv-cache] listener ready on {}",
            config.socket_path.display()
        );
    }

    // Await server completion or OS termination signal
    tokio::select! {
        _ = sigint.recv() => {
            if config.verbose {
                eprintln!("[jero-kv-cache] received SIGINT (Ctrl+C), initiating graceful shutdown...");
            }
            server.shutdown();
            shutdown_handle.notify_waiters();
            shutdown_handle.notify_one();
        }
        _ = sigterm.recv() => {
            if config.verbose {
                eprintln!("[jero-kv-cache] received SIGTERM, initiating graceful shutdown...");
            }
            server.shutdown();
            shutdown_handle.notify_waiters();
            shutdown_handle.notify_one();
        }
        res = server_task => {
            match res {
                Ok(Ok(())) => {}
                Ok(Err(e)) => {
                    eprintln!("[error] server loop encountered error: {e}");
                    return ExitCode::from(1);
                }
                Err(e) => {
                    eprintln!("[error] server task panicked: {e}");
                    return ExitCode::from(1);
                }
            }
        }
    }

    if config.verbose {
        eprintln!("[jero-kv-cache] shutdown completed, unlinking socket");
    }

    drop(socket_guard);
    if config.socket_path.exists() {
        let _ = fs::remove_file(&config.socket_path);
    }

    std::process::exit(0);
}

#[cfg(test)]
mod tests {
    use super::*;
    use jero_kv_cache::server::{DEFAULT_SOCKET_PATH, ENV_KV_SOCKET};
    use std::sync::Mutex;

    static ENV_LOCK: Mutex<()> = Mutex::new(());

    #[test]
    fn test_socket_precedence_cli_over_env_over_default() {
        let _guard = ENV_LOCK.lock().expect("lock env mutex");
        let prev = env::var_os(ENV_KV_SOCKET);

        // 1. Default when env var is unset
        // SAFETY: Protected by ENV_LOCK across tests in this binary.
        unsafe {
            env::remove_var(ENV_KV_SOCKET);
        }
        let cfg_default = KvConfig::parse_args(["jero-kv-cache".to_owned()].into_iter())
            .expect("parse default")
            .expect("config");
        assert_eq!(cfg_default.socket_path, PathBuf::from(DEFAULT_SOCKET_PATH));

        // 2. Env var fallback ahead of DEFAULT_SOCKET_PATH
        // SAFETY: Protected by ENV_LOCK across tests in this binary.
        unsafe {
            env::set_var(ENV_KV_SOCKET, "/tmp/env-kv.sock");
        }
        let cfg_env = KvConfig::parse_args(["jero-kv-cache".to_owned()].into_iter())
            .expect("parse env")
            .expect("config");
        assert_eq!(cfg_env.socket_path, PathBuf::from("/tmp/env-kv.sock"));

        // 3. CLI --socket overrides JERO_KV_SOCKET
        let cfg_cli = KvConfig::parse_args(
            [
                "jero-kv-cache".to_owned(),
                "--socket".to_owned(),
                "/tmp/cli-kv.sock".to_owned(),
            ]
            .into_iter(),
        )
        .expect("parse cli")
        .expect("config");
        assert_eq!(cfg_cli.socket_path, PathBuf::from("/tmp/cli-kv.sock"));

        // Restore original environment state
        // SAFETY: Protected by ENV_LOCK across tests in this binary.
        unsafe {
            match prev {
                Some(v) => env::set_var(ENV_KV_SOCKET, v),
                None => env::remove_var(ENV_KV_SOCKET),
            }
        }
    }
}
