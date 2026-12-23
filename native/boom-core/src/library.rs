//! Asset library (library.py / library.js): browse the local catalog (data/catalog.db), see what is downloaded, delete
//! assets, and run downloads and catalog syncs as background jobs.
//!
//! Downloading and building an asset's game data needs Hugging Face and USD, which only the Python side has, so a job
//! runs `python -m app.boom.library_cli` in the repository root and follows its output (see that file). One job runs at
//! a time, the rest wait; an identical job that is still waiting or running is not queued twice.
use rusqlite::{Connection, OpenFlags};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::{mpsc, Arc, Mutex};

pub const PAGE: usize = 8;

#[derive(Debug, Clone, PartialEq)]
pub struct Row {
    pub name: String,
    pub download_bytes: u64,
}

/// What `data/<name>` holds (a downloaded SimReady asset or one imported from a glb).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Local {
    Absent,
    /// Files are there but there is no game data (`boom/`): not playable; downloading again repairs it.
    Partial,
    Ready,
}

pub fn catalog_path(data: &Path) -> PathBuf {
    std::env::var_os("BOOM_CATALOG_DB").map(PathBuf::from).unwrap_or_else(|| data.join("catalog.db"))
}

/// Rows of the catalog whose name contains `q` (case-insensitive), `limit` of them from `offset`, and the total number
/// of matches. `Ok(None)`: no catalog yet (never synced).
pub fn query(db: &Path, q: &str, limit: usize, offset: usize) -> Result<Option<(usize, Vec<Row>)>, String> {
    if !db.exists() {
        return Ok(None); // do not create an empty database just by looking
    }
    let con = Connection::open_with_flags(db, OpenFlags::SQLITE_OPEN_READ_ONLY).map_err(|e| e.to_string())?;
    let total: Result<i64, _> = con.query_row("SELECT count(*) FROM assets WHERE instr(lower(name), lower(?1)) > 0", [q], |r| r.get(0));
    let Ok(total) = total else { return Ok(None) }; // no assets table yet
    if total == 0 && q.is_empty() {
        return Ok(None);
    }
    let mut st = con.prepare("SELECT name, download_bytes FROM assets WHERE instr(lower(name), lower(?1)) > 0 ORDER BY lower(name) LIMIT ?2 OFFSET ?3")
        .map_err(|e| e.to_string())?;
    let rows = st.query_map((q, limit as i64, offset as i64), |r| Ok(Row { name: r.get(0)?, download_bytes: r.get::<_, i64>(1)?.max(0) as u64 }))
        .map_err(|e| e.to_string())?.collect::<Result<Vec<_>, _>>().map_err(|e| e.to_string())?;
    Ok(Some((total as usize, rows)))
}

pub fn in_catalog(db: &Path, name: &str) -> bool {
    matches!(query(db, name, 50, 0), Ok(Some((_, rows))) if rows.iter().any(|r| r.name == name))
}

/// Marker of an asset made by `boom-sim import` (prepare::import) from a glb: such a folder has no SimReady files.
pub const IMPORT_MARKER: &str = ".metadata/boom.import.json";

/// A name that can be a folder of data/: ASCII letters, digits, `_` and `-`.
pub fn safe_name(name: &str) -> bool {
    !name.is_empty() && name.chars().all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-')
}

pub fn local_state(data: &Path, name: &str) -> Local {
    let dir = data.join(name);
    if !safe_name(name) || !(dir.join(".metadata/com.nvidia.simready.root_usds.json").exists() || dir.join(IMPORT_MARKER).exists()) {
        return Local::Absent;
    }
    if dir.join("boom/physics.json").exists() && dir.join("boom/pieces.glb").exists() { Local::Ready } else { Local::Partial }
}

/// Downloaded assets (folders with the SimReady root-USD metadata) and imported ones (`IMPORT_MARKER`), by name, and
/// what each is.
pub fn local_assets(data: &Path) -> Vec<(String, Local)> {
    let Ok(rd) = std::fs::read_dir(data) else { return vec![] };
    let mut v: Vec<(String, Local)> = rd.flatten().filter(|e| e.path().is_dir())
        .filter_map(|e| e.file_name().into_string().ok()).map(|n| { let s = local_state(data, &n); (n, s) })
        .filter(|(_, s)| *s != Local::Absent).collect();
    v.sort_by_key(|(n, _)| n.to_lowercase());
    v
}

/// Size on disk of `data/<name>`, in bytes.
pub fn disk_bytes(dir: &Path) -> u64 {
    std::fs::read_dir(dir).map(|rd| rd.flatten().map(|e| match e.metadata() {
        Ok(m) if m.is_dir() => disk_bytes(&e.path()),
        Ok(m) => m.len(),
        Err(_) => 0,
    }).sum()).unwrap_or(0)
}

/// Delete a downloaded asset. Only a folder that `local_assets` lists can go (so never `_vendor` or the catalog).
pub fn delete_asset(data: &Path, name: &str) -> Result<(), String> {
    if local_state(data, name) == Local::Absent {
        return Err(format!("{name} is not a downloaded asset"));
    }
    std::fs::remove_dir_all(data.join(name)).map_err(|e| format!("{name}: {e}"))
}

/// `1.2 MB` style size.
pub fn human(bytes: u64) -> String {
    let b = bytes as f64;
    if b >= 1e9 { format!("{:.1} GB", b / 1e9) } else if b >= 1e6 { format!("{:.1} MB", b / 1e6) } else { format!("{:.0} KB", b / 1e3) }
}

// ---------------------------------------------------------------- jobs
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Kind {
    Download(String),
    Sync,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum State {
    Queued,
    Downloading,
    Preparing,
    Syncing,
    Done(String),
    Error(String),
}

#[derive(Debug, Clone)]
pub struct Job {
    pub id: usize,
    pub kind: Kind,
    pub state: State,
    /// Download progress (files fetched, in percent) while it is known.
    pub percent: Option<u8>,
}

impl Job {
    pub fn active(&self) -> bool {
        !matches!(self.state, State::Done(_) | State::Error(_))
    }
}

/// One line of the Python side's output.
#[derive(Debug, PartialEq, Eq)]
pub enum Update {
    State(State),
    Percent(u8),
}

pub fn parse_line(line: &str) -> Option<Update> {
    let line = line.trim();
    let (word, rest) = line.split_once(' ').unwrap_or((line, ""));
    match (word, rest) {
        ("state", "downloading") => Some(Update::State(State::Downloading)),
        ("state", "preparing") => Some(Update::State(State::Preparing)),
        ("state", "syncing") => Some(Update::State(State::Syncing)),
        ("done", m) => Some(Update::State(State::Done(m.to_string()))),
        ("error", m) => Some(Update::State(State::Error(m.to_string()))),
        _ => None,
    }
}

/// Percentage in a progress-bar chunk such as `Fetching 20 files:  35%|###5   | 7/20`.
pub fn parse_percent(chunk: &str) -> Option<u8> {
    let i = chunk.find('%')?;
    let digits: String = chunk[..i].chars().rev().take_while(|c| c.is_ascii_digit()).collect::<Vec<_>>().into_iter().rev().collect();
    digits.parse::<u8>().ok().filter(|p| *p <= 100)
}

/// The Python that runs the library CLI: $BOOM_PYTHON, else ~/.venv, else whatever `python` is on the PATH.
pub fn python() -> PathBuf {
    if let Some(p) = std::env::var_os("BOOM_PYTHON") {
        return p.into();
    }
    let venv = std::env::var_os("USERPROFILE").or_else(|| std::env::var_os("HOME")).map(PathBuf::from)
        .map(|h| h.join(if cfg!(windows) { ".venv/Scripts/python.exe" } else { ".venv/bin/python" }));
    venv.filter(|p| p.exists()).unwrap_or_else(|| "python".into())
}

type Launcher = Box<dyn Fn(&Kind) -> Command + Send>;

#[derive(Clone)]
pub struct Jobs {
    list: Arc<Mutex<Vec<Job>>>,
    tx: mpsc::Sender<usize>,
}

/// Keep this many finished jobs.
const KEEP: usize = 30;

impl Jobs {
    /// Jobs that run the library CLI with `python` in `root` (the repository root: the CLI's data folder is `data/` there).
    pub fn new(root: PathBuf, python: PathBuf) -> Jobs {
        Jobs::with_launcher(Box::new(move |k| {
            let mut c = Command::new(&python);
            // the repository's own code, run from its root (`-m` finds `app` there; the data folder is `data/` there)
            c.current_dir(&root).args(["-X", "utf8", "-m", "app.boom.library_cli"]);
            match k {
                Kind::Download(n) => c.args(["download", n]),
                Kind::Sync => c.arg("sync"),
            };
            c
        }))
    }

    pub fn with_launcher(launch: Launcher) -> Jobs {
        let list = Arc::new(Mutex::new(Vec::<Job>::new()));
        let (tx, rx) = mpsc::channel::<usize>();
        let l = list.clone();
        std::thread::Builder::new().name("boom-library".into()).spawn(move || {
            for id in rx {
                let kind = l.lock().unwrap().iter().find(|j| j.id == id).map(|j| j.kind.clone());
                if let Some(kind) = kind {
                    run(&l, id, launch(&kind));
                }
            }
        }).expect("spawn the library worker");
        Jobs { list, tx }
    }

    /// Queue a job; an identical one still waiting or running is returned instead. Returns its id.
    pub fn submit(&self, kind: Kind) -> usize {
        let mut l = self.list.lock().unwrap();
        if let Some(j) = l.iter().find(|j| j.kind == kind && j.active()) {
            return j.id;
        }
        let id = l.iter().map(|j| j.id).max().map_or(1, |m| m + 1);
        l.push(Job { id, kind, state: State::Queued, percent: None });
        let finished: Vec<usize> = l.iter().filter(|j| !j.active()).map(|j| j.id).collect();
        if finished.len() > KEEP {
            let drop: Vec<usize> = finished[..finished.len() - KEEP].to_vec();
            l.retain(|j| !drop.contains(&j.id));
        }
        let _ = self.tx.send(id);
        id
    }

    pub fn snapshot(&self) -> Vec<Job> {
        self.list.lock().unwrap().clone()
    }

    /// The newest job for this kind, if any.
    pub fn latest(&self, kind: &Kind) -> Option<Job> {
        self.list.lock().unwrap().iter().rev().find(|j| &j.kind == kind).cloned()
    }

    pub fn busy(&self) -> bool {
        self.list.lock().unwrap().iter().any(Job::active)
    }
}

fn set(l: &Mutex<Vec<Job>>, id: usize, f: impl FnOnce(&mut Job)) {
    if let Some(j) = l.lock().unwrap().iter_mut().find(|j| j.id == id) {
        f(j);
    }
}

fn run(l: &Arc<Mutex<Vec<Job>>>, id: usize, mut cmd: Command) {
    use std::io::{BufRead, BufReader, Read};
    cmd.stdout(Stdio::piped()).stderr(Stdio::piped()).stdin(Stdio::null());
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x0800_0000); // CREATE_NO_WINDOW
    }
    let mut child = match cmd.spawn() {
        Ok(c) => c,
        Err(e) => return set(l, id, |j| j.state = State::Error(format!("cannot start Python ({cmd:?}): {e}"))),
    };
    set(l, id, |j| j.state = if j.kind == Kind::Sync { State::Syncing } else { State::Downloading });
    let stderr = child.stderr.take().expect("piped");
    let l2 = l.clone();
    let err = std::thread::spawn(move || {
        // the progress bar redraws one line with \r: read raw chunks and look for a percentage in each
        let mut buf = [0u8; 512];
        let mut r = stderr;
        let mut all = String::new();
        while let Ok(n @ 1..) = r.read(&mut buf) {
            let s = String::from_utf8_lossy(&buf[..n]);
            if let Some(p) = parse_percent(&s) {
                set(&l2, id, |j| if j.state == State::Downloading { j.percent = Some(p) });
            }
            all.push_str(&s);
            if all.len() > 4000 {
                all = all[all.len() - 2000..].to_string();
            }
        }
        all
    });
    let mut ended = false;
    for line in BufReader::new(child.stdout.take().expect("piped")).lines().map_while(Result::ok) {
        match parse_line(&line) {
            Some(Update::State(s)) => { ended |= matches!(s, State::Done(_) | State::Error(_)); set(l, id, |j| j.state = s) }
            Some(Update::Percent(p)) => set(l, id, |j| j.percent = Some(p)),
            None => {}
        }
    }
    let status = child.wait();
    let stderr_text = err.join().unwrap_or_default();
    if !ended {
        let last = stderr_text.rsplit(['\r', '\n']).find(|s| !s.trim().is_empty()).unwrap_or("").trim().to_string();
        set(l, id, |j| j.state = State::Error(format!("the Python side stopped ({}): {last}", status.map_or("?".into(), |s| s.to_string()))));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{Duration, Instant};

    fn wait(jobs: &Jobs, id: usize) -> Job {
        let end = Instant::now() + Duration::from_secs(30);
        loop {
            let j = jobs.snapshot().into_iter().find(|j| j.id == id).unwrap();
            if !j.active() || Instant::now() > end {
                return j;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
    }

    fn shell(script: &'static str) -> Launcher {
        Box::new(move |_| {
            let mut c = Command::new("cmd");
            c.args(["/C", script]);
            c
        })
    }

    #[test]
    fn lines_are_parsed() {
        assert_eq!(parse_line("state downloading"), Some(Update::State(State::Downloading)));
        assert_eq!(parse_line("done ready to play\r\n"), Some(Update::State(State::Done("ready to play".into()))));
        assert_eq!(parse_line("error boom: bad"), Some(Update::State(State::Error("boom: bad".into()))));
        assert_eq!(parse_line("Fetching 20 files"), None);
        assert_eq!(parse_percent("Fetching 20 files:  35%|###5   | 7/20"), Some(35));
        assert_eq!(parse_percent("100%|####|"), Some(100));
        assert_eq!(parse_percent("no number"), None);
    }

    #[cfg(windows)]
    #[test]
    fn a_job_follows_the_output_and_jobs_run_one_after_another() {
        let jobs = Jobs::with_launcher(shell("echo state downloading&echo state preparing&echo done ready to play"));
        let a = jobs.submit(Kind::Download("a".into()));
        let b = jobs.submit(Kind::Download("b".into()));
        assert_ne!(a, b);
        assert_eq!(wait(&jobs, a).state, State::Done("ready to play".into()));
        assert_eq!(wait(&jobs, b).state, State::Done("ready to play".into()));
    }

    #[cfg(windows)]
    #[test]
    fn an_identical_active_job_is_not_queued_twice() {
        let jobs = Jobs::with_launcher(shell("ping -n 2 127.0.0.1 >nul&echo done ok"));
        let a = jobs.submit(Kind::Sync);
        assert_eq!(jobs.submit(Kind::Sync), a);
        assert_eq!(wait(&jobs, a).state, State::Done("ok".into()));
        assert_ne!(jobs.submit(Kind::Sync), a, "a finished job does not block a new one");
    }

    #[cfg(windows)]
    #[test]
    fn a_failure_and_a_silent_exit_become_errors() {
        let jobs = Jobs::with_launcher(shell("echo error no network&exit 1"));
        assert_eq!(wait(&jobs, jobs.submit(Kind::Sync)).state, State::Error("no network".into()));
        let jobs = Jobs::with_launcher(shell("exit 3"));
        assert!(matches!(wait(&jobs, jobs.submit(Kind::Sync)).state, State::Error(m) if m.contains("stopped")));
        let jobs = Jobs::with_launcher(Box::new(|_| Command::new("definitely-not-a-program")));
        assert!(matches!(wait(&jobs, jobs.submit(Kind::Sync)).state, State::Error(m) if m.contains("cannot start")));
    }

    #[test]
    fn the_real_catalog_can_be_searched() {
        let data = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../data");
        let db = data.join("catalog.db");
        if !db.exists() {
            return;
        }
        let (total, rows) = query(&db, "tv", 5, 0).unwrap().unwrap();
        assert!(total >= 1 && rows.iter().all(|r| r.name.to_lowercase().contains("tv")));
        let (all, first) = query(&db, "", 1, 0).unwrap().unwrap();
        assert!(all > 100);
        assert!(in_catalog(&db, &first[0].name) && !in_catalog(&db, "no_such_asset_zz"));
        assert!(query(&data.join("nope.db"), "", 1, 0).unwrap().is_none());
        assert_eq!(local_state(&data, "monitor_c01"), Local::Ready);
        assert_eq!(local_state(&data, "_vendor"), Local::Absent);
        assert_eq!(local_state(&data, "../data"), Local::Absent);
        assert!(delete_asset(&data, "_vendor").is_err());
    }

    #[test]
    fn delete_removes_only_a_downloaded_asset() {
        let tmp = std::env::temp_dir().join(format!("boom_lib_{}", std::process::id()));
        let a = tmp.join("x_a01");
        std::fs::create_dir_all(a.join(".metadata")).unwrap();
        std::fs::write(a.join(".metadata/com.nvidia.simready.root_usds.json"), "[]").unwrap();
        std::fs::create_dir_all(tmp.join("other")).unwrap();
        assert_eq!(local_assets(&tmp), vec![("x_a01".to_string(), Local::Partial)]);
        assert!(delete_asset(&tmp, "other").is_err() && tmp.join("other").exists());
        delete_asset(&tmp, "x_a01").unwrap();
        assert!(!a.exists() && local_assets(&tmp).is_empty());
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn an_imported_asset_is_listed_and_ready() {
        let tmp = std::env::temp_dir().join(format!("boom_lib_import_{}", std::process::id()));
        let a = tmp.join("imp_a");
        std::fs::create_dir_all(a.join("boom")).unwrap();
        std::fs::create_dir_all(a.join(".metadata")).unwrap();
        assert!(local_assets(&tmp).is_empty(), "no marker: not an asset");
        std::fs::write(a.join(IMPORT_MARKER), "{}").unwrap();
        assert_eq!(local_assets(&tmp), vec![("imp_a".to_string(), Local::Partial)]);
        std::fs::write(a.join("boom/physics.json"), "{}").unwrap();
        std::fs::write(a.join("boom/pieces.glb"), "").unwrap();
        assert_eq!(local_state(&tmp, "imp_a"), Local::Ready);
        delete_asset(&tmp, "imp_a").unwrap();
        let _ = std::fs::remove_dir_all(&tmp);
    }
}
