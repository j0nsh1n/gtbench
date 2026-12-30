//! What the fakes of the card and timing tests share: each test program starts itself as a system or a probe.

use super::{text, tool};
use gtbench::card::Claim;
use serde_json::{json, Value};
use std::io::Write;
use std::path::Path;
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

/// How long a test waits for another process, and how long a fake lives at most.
pub const WAIT: Duration = Duration::from_secs(60);
pub const FAKE_LIFE: Duration = Duration::from_secs(120);

/// This test program as one of its own fakes; its arguments follow.
pub fn fake(name: &str) -> String {
    let program = std::env::current_exe().unwrap();
    format!("{} --exact --ignored {name} --", text(&program))
}

pub fn journal(dir: &Path) -> Vec<String> {
    let text = std::fs::read_to_string(dir.join("journal")).unwrap_or_default();
    text.lines().map(String::from).collect()
}

/// Notes that `who` ran and whether the card was claimed then; returns how often `who` has run.
pub fn note(dir: &Path, who: &str) -> usize {
    let claimed = match Claim::take(&dir.join("card.lock")) {
        Ok(_) => "free",
        Err(_) => "held",
    };
    let mut file = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(dir.join("journal"))
        .unwrap();
    writeln!(file, "{who} {claimed}").unwrap();
    journal(dir).iter().filter(|l| l.starts_with(who)).count()
}

pub fn wait_for(what: &str, mut done: impl FnMut() -> bool) {
    let start = Instant::now();
    while !done() {
        assert!(start.elapsed() < WAIT, "{what} did not happen");
        std::thread::sleep(Duration::from_millis(10));
    }
}

/// Locks `alive`, says `ready`, and stays until it is stopped.
pub fn hang(dir: &Path) {
    let _alive = Claim::take(&dir.join("alive")).unwrap();
    std::fs::write(dir.join("ready"), "").unwrap();
    std::thread::sleep(FAKE_LIFE);
}

/// Says `ready` and waits for `go`.
pub fn wait_for_go(dir: &Path) {
    std::fs::write(dir.join("ready"), "").unwrap();
    let start = Instant::now();
    while !dir.join("go").exists() && start.elapsed() < FAKE_LIFE {
        std::thread::sleep(Duration::from_millis(10));
    }
}

/// Starts the test `fake_leftover` of this program, which outlives the caller by some seconds.
pub fn leave_behind(dir: &Path) {
    let program = std::env::current_exe().unwrap();
    // Without the claim on the card, so that only the log can tell that it is there.
    Command::new(program)
        .args(["--exact", "--ignored", "fake_leftover", "--", text(dir)])
        .stdin(Stdio::null())
        .spawn()
        .unwrap();
}

/// The body of the test `fake_leftover`.
pub fn leftover() {
    // Somebody may run the ignored tests by hand.
    if std::env::args().any(|a| a == "--") {
        std::thread::sleep(Duration::from_secs(5));
    }
}

/// Kills the tool, started with `args`, while its system waits for `go`: the claim on `lock` lasts
/// as long as that system.
pub fn kill_while_running(args: &[&str], dir: &Path, lock: &Path) {
    let mut harness = tool(args)
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .unwrap();
    wait_for("the system's start", || dir.join("ready").exists());
    harness.kill().unwrap();
    harness.wait().unwrap();
    let held = !claimable(lock);
    std::fs::write(dir.join("go"), "").unwrap();
    assert!(held, "the claim ended with the harness");
    wait_for("the end of the claim", || claimable(lock));
}

pub fn reading(load: Value) -> Value {
    json!({
        "schema": "gtbench.card/1",
        "load_percent": load,
        "cards": [{
            "name": "made-up card", "driver": "made-up 1", "clock_mhz": 500,
            "memory_clock_mhz": 1000, "temperature_c": 40, "power_w": 30,
            "power_limit_w": 200, "power_profile": "auto"
        }],
        "system": "made-up system",
        "power_plan": "balanced"
    })
}

pub fn claimable(path: &Path) -> bool {
    Claim::take(path).is_ok()
}
