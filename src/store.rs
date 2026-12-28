//! Files on the user's machine: one directory, mode 0700, every file 0600.

use std::fs::{self, File};
use std::io::Write;
use std::os::unix::fs::{DirBuilderExt, OpenOptionsExt, PermissionsExt};
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use serde_json::{json, Value};

const LOCK: &str = "polyphemus-mcp.lock";
/// The scratch directories of this process, for [`drop_scratch`].
static LIVE: Mutex<Vec<PathBuf>> = Mutex::new(Vec::new());

pub struct Store {
    pub dir: PathBuf,
}

/// 16 random bytes in hex.
pub fn random_id() -> Result<String, String> {
    let mut b = [0u8; 16];
    getrandom::getrandom(&mut b).map_err(|e| e.to_string())?;
    Ok(hex::encode(b))
}

pub fn is_id(s: &str) -> bool {
    s.len() == 32 && s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

impl Store {
    /// `POLYPHEMUS_HOME`, else `$XDG_DATA_HOME/polyphemus-mcp`.
    pub fn open() -> Result<Self, String> {
        let var = |k: &str| std::env::var_os(k).filter(|v| !v.is_empty()).map(PathBuf::from);
        let dir = var("POLYPHEMUS_HOME")
            .or_else(|| var("XDG_DATA_HOME").map(|d| d.join("polyphemus-mcp")))
            .or_else(|| var("HOME").map(|d| d.join(".local/share/polyphemus-mcp")))
            .ok_or("HOME is not set")?;
        Store::at(dir)
    }

    pub fn at(dir: PathBuf) -> Result<Self, String> {
        let s = Store { dir: std::path::absolute(dir).map_err(|e| e.to_string())? };
        s.folder("")?;
        // The lock is always the first file, so a directory without it belongs to something else.
        let used = fs::read_dir(&s.dir).map_err(|e| e.to_string())?.next().is_some();
        if used && !s.dir.join(LOCK).is_file() {
            return Err(format!("{} holds other files; polyphemus-mcp needs a directory of its own", s.dir.display()));
        }
        s.locked(|| Ok(()))?;
        s.folder("results")?;
        fs::set_permissions(&s.dir, fs::Permissions::from_mode(0o700)).map_err(|e| e.to_string())?;
        s.sweep()?;
        Ok(s)
    }

    pub fn folder(&self, name: &str) -> Result<PathBuf, String> {
        let d = self.dir.join(name);
        let made = fs::DirBuilder::new().recursive(true).mode(0o700).create(&d);
        made.map(|()| d.clone()).map_err(|e| format!("{}: {e}", d.display()))
    }

    /// Runs `f` while no other process changes the store. Not reentrant.
    fn locked<T>(&self, f: impl FnOnce() -> Result<T, String>) -> Result<T, String> {
        let mut o = fs::OpenOptions::new();
        let lock = o.write(true).create(true).truncate(false).mode(0o600).open(self.dir.join(LOCK));
        let lock = lock.map_err(|e| format!("lock: {e}"))?;
        lock.lock().map_err(|e| format!("lock: {e}"))?;
        f()
    }

    /// Removes what a killed process left: scratch directories nobody holds, half-written files.
    fn sweep(&self) -> Result<(), String> {
        self.locked(|| {
            let results = self.dir.join("results");
            for e in [&self.dir, &results].into_iter().filter_map(|d| fs::read_dir(d).ok()).flatten().flatten() {
                let (name, path) = (e.file_name().to_string_lossy().into_owned(), e.path());
                if name.strip_suffix(".part").and_then(|n| n.rsplit('.').next()).is_some_and(is_id) {
                    let _ = fs::remove_file(&path);
                } else if name.strip_prefix("tmp-").is_some_and(is_id) {
                    let Ok(d) = File::open(&path) else { continue };
                    if d.try_lock().is_ok() {
                        let _ = fs::remove_dir_all(&path);
                    }
                }
            }
            Ok(())
        })
    }

    /// Written beside the target, then renamed over it.
    pub fn write(&self, path: &Path, bytes: &[u8]) -> Result<(), String> {
        let part = path.with_extension(format!("{}.part", random_id()?));
        let run = || -> std::io::Result<()> {
            let mut f = fs::OpenOptions::new().write(true).create_new(true).mode(0o600).open(&part)?;
            f.write_all(bytes)?;
            f.sync_all()?;
            fs::rename(&part, path)
        };
        run().map_err(|e| {
            let _ = fs::remove_file(&part);
            format!("{}: {e}", path.display())
        })
    }

    fn json(&self, path: &Path) -> Result<Option<Value>, String> {
        match fs::read(path) {
            Ok(b) => serde_json::from_slice(&b).map(Some).map_err(|e| format!("{}: {e}", path.display())),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
            Err(e) => Err(format!("{}: {e}", path.display())),
        }
    }

    pub fn config(&self) -> Result<Value, String> {
        Ok(self.json(&self.dir.join("config.json"))?.unwrap_or_else(|| json!({})))
    }

    /// Changes the config as it is now; an error from `f` leaves it alone.
    pub fn edit_config<T>(&self, f: impl FnOnce(&mut Value) -> Result<T, String>) -> Result<T, String> {
        self.locked(|| {
            let mut c = self.config()?;
            let out = f(&mut c)?;
            self.write(&self.dir.join("config.json"), c.to_string().as_bytes())?;
            Ok(out)
        })
    }

    fn result_path(&self, id: &str) -> Result<PathBuf, String> {
        if is_id(id) { Ok(self.dir.join("results").join(format!("{id}.json"))) } else { Err("no such result".into()) }
    }

    pub fn result(&self, id: &str) -> Result<Value, String> {
        self.json(&self.result_path(id)?)?.ok_or_else(|| "no such result".into())
    }

    pub fn save_result(&self, id: &str, v: &Value) -> Result<(), String> {
        let path = self.result_path(id)?;
        self.locked(|| self.write(&path, v.to_string().as_bytes()))
    }

    /// Changes a result as it is now and returns it; fails when it was deleted meanwhile.
    pub fn edit_result(&self, id: &str, f: impl FnOnce(&mut Value)) -> Result<Value, String> {
        let path = self.result_path(id)?;
        self.locked(|| {
            let mut v = self.result(id)?;
            f(&mut v);
            self.write(&path, v.to_string().as_bytes())?;
            Ok(v)
        })
    }

    pub fn delete_result(&self, id: &str) -> Result<(), String> {
        let path = self.result_path(id)?;
        self.locked(|| fs::remove_file(path).map_err(|_| "no such result".into()))
    }

    /// Newest first.
    pub fn results(&self) -> Result<Vec<(String, Value)>, String> {
        let mut all = Vec::new();
        for e in fs::read_dir(self.dir.join("results")).map_err(|e| e.to_string())?.flatten() {
            let name = e.file_name().to_string_lossy().into_owned();
            let Some(id) = name.strip_suffix(".json").filter(|id| is_id(id)) else { continue };
            if let Some(v) = self.json(&e.path())? {
                all.push((id.to_string(), v));
            }
        }
        all.sort_by_key(|(_, v)| std::cmp::Reverse(v["at"].as_u64()));
        Ok(all)
    }
}

/// A 0700 directory removed on drop; it holds the plaintext input and output of one run.
pub struct Scratch {
    pub dir: PathBuf,
    /// Its lock tells [`Store::sweep`] that the directory is in use.
    _held: File,
}

impl Scratch {
    pub fn new(s: &Store) -> Result<Self, String> {
        s.locked(|| {
            let dir = s.folder(&format!("tmp-{}", random_id()?))?;
            let held = File::open(&dir).and_then(|f| f.lock().map(|()| f)).map_err(|e| e.to_string())?;
            LIVE.lock().unwrap().push(dir.clone());
            Ok(Scratch { dir, _held: held })
        })
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.dir);
        LIVE.lock().unwrap().retain(|d| *d != self.dir);
    }
}

/// For a process about to end without running destructors.
pub fn drop_scratch() {
    for d in LIVE.lock().unwrap().iter() {
        // A native program may still be adding files.
        (0..5).any(|_| fs::remove_dir_all(d).is_ok() || !d.exists());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn files_are_private_and_ids_cannot_leave_the_folder() {
        let t = tempfile::tempdir().unwrap();
        let s = Store::at(t.path().join("home")).unwrap();
        s.edit_config(|c| { c["token"] = "x".into(); Ok(()) }).unwrap();
        let mode = |p: &Path| fs::metadata(p).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode(&s.dir), 0o700);
        assert_eq!(mode(&s.dir.join("config.json")), 0o600);
        for bad in ["../config", "", "a", "/etc/passwd"] {
            assert!(s.result(bad).is_err() && s.save_result(bad, &json!(1)).is_err());
        }
        let id = random_id().unwrap();
        s.save_result(&id, &json!({"at": 1})).unwrap();
        assert_eq!(s.results().unwrap().len(), 1);
        let kept = { Scratch::new(&s).unwrap().dir.clone() };
        assert!(!kept.exists());
    }

    #[test]
    fn a_new_process_removes_what_a_killed_one_left() {
        let t = tempfile::tempdir().unwrap();
        let s = Store::at(t.path().join("home")).unwrap();
        let live = Scratch::new(&s).unwrap();
        let dead = s.folder(&format!("tmp-{}", random_id().unwrap())).unwrap();
        fs::write(dead.join("x.bin"), "photo").unwrap();
        let half = s.dir.join(format!("results/a.{}.part", random_id().unwrap()));
        fs::write(&half, "half").unwrap();
        Store::at(s.dir.clone()).unwrap();
        assert!(live.dir.exists() && !dead.exists() && !half.exists());
    }

    #[test]
    fn a_directory_with_other_files_is_left_alone() {
        let t = tempfile::tempdir().unwrap();
        fs::create_dir(t.path().join("keys")).unwrap();
        assert!(Store::at(t.path().into()).is_err());
        assert!(!t.path().join(LOCK).exists() && !t.path().join("results").exists());
    }

    #[test]
    fn simultaneous_changes_all_land() {
        let t = tempfile::tempdir().unwrap();
        let s = Store::at(t.path().join("home")).unwrap();
        let id = random_id().unwrap();
        s.save_result(&id, &json!({"n": 0})).unwrap();
        std::thread::scope(|scope| {
            for i in 0..8 {
                let (s, id) = (&s, &id);
                scope.spawn(move || {
                    for _ in 0..10 {
                        s.edit_result(id, |r| r["n"] = (r["n"].as_u64().unwrap() + 1).into()).unwrap();
                        s.edit_config(|c| { c[format!("k{i}")] = 1.into(); Ok(()) }).unwrap();
                    }
                });
            }
        });
        assert_eq!(s.result(&id).unwrap()["n"], 80);
        assert_eq!(s.config().unwrap().as_object().unwrap().len(), 8);
        s.delete_result(&id).unwrap();
        assert!(s.edit_result(&id, |r| r["n"] = 1.into()).is_err() && s.result(&id).is_err());
    }
}
