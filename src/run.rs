//! Linking, keys, model files and one analysis from photo to decrypted result.

use std::fs;
use std::io::Write;
use std::os::unix::fs::symlink;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use serde_json::{json, Map, Value};

use crate::api::Api;
use crate::face::{self, Taken};
use crate::special::{self, About};
use crate::store::{self, Scratch, Store};
use crate::{detect, img, pack};

pub const MODELS: [&str; 5] = ["face", "fundus", "eye", "skin", "tongue"];
pub const NOTICE: &str = "Research software, not a medical device. This is not a diagnosis. \
Do not start, stop or dose any treatment from it. A doctor decides.";
const MAX_PHOTO: u64 = 64 << 20;
const SET: &str = "q128";
/// SHA-256 of every model file this version runs; the server cannot substitute another.
const PINNED: &str = include_str!("../assets/models.json");
const GONE: &str = "The server no longer has it.";

pub struct Ask {
    pub path: String,
    pub model: String,
    pub kind: String,
    pub about: About,
    pub taken: Option<String>,
    /// Pay for the same analysis again.
    pub again: bool,
}

pub fn now() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs())
}

/// Civil date (UTC) of a Unix day count, after Howard Hinnant's `civil_from_days`.
fn date(days: i64) -> (i32, u32, u32) {
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    ((yoe + era * 400 + i64::from(m <= 2)) as i32, m as u32, (doy - (153 * mp + 2) / 5 + 1) as u32)
}

/// `polyfhe` and `polyembed`: `POLYPHEMUS_NATIVE`, beside this program, or the build tree.
fn native(name: &str) -> Result<PathBuf, String> {
    let set = std::env::var_os("POLYPHEMUS_NATIVE").map(PathBuf::from);
    let beside = std::env::current_exe().ok().and_then(|p| p.parent().map(Path::to_path_buf));
    let built = PathBuf::from(concat!(env!("CARGO_MANIFEST_DIR"), "/native/build"));
    let found = [set, beside, Some(built)].into_iter().flatten().map(|d| d.join(name)).find(|p| p.is_file());
    found.ok_or_else(|| format!("{name} is not installed beside polyphemus-mcp"))
}

fn tool(name: &str, args: &[&Path], stdin: &[u8]) -> Result<Vec<u8>, String> {
    let mut c = Command::new(native(name)?);
    c.args(args).stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::piped());
    let mut child = c.spawn().map_err(|e| format!("{name}: {e}"))?;
    let sent = child.stdin.take().map(|mut i| i.write_all(stdin));
    let out = child.wait_with_output().map_err(|e| format!("{name}: {e}"))?;
    if !out.status.success() || matches!(sent, Some(Err(_))) {
        let why = String::from_utf8_lossy(&out.stderr);
        return Err(format!("{name} failed: {}", why.trim().trim_start_matches("error: ")));
    }
    Ok(out.stdout)
}

fn embed(pte: &Path, side: usize, views: &[Vec<f32>]) -> Result<Vec<Vec<f32>>, String> {
    let bytes: Vec<u8> = views.iter().flatten().flat_map(|v| v.to_le_bytes()).collect();
    let (s, n) = (side.to_string(), views.len().to_string());
    let out = tool("polyembed", &[pte, Path::new(&s), Path::new(&n)], &bytes)?;
    let z: Vec<f32> = out.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect();
    if z.len() != views.len() * 256 {
        return Err("the embedder returned the wrong size".into());
    }
    Ok(z.chunks_exact(256).map(<[f32]>::to_vec).collect())
}

fn doubles(v: &[f64]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn read(p: &Path) -> Result<Vec<u8>, String> {
    fs::read(p).map_err(|e| format!("{}: {e}", p.display()))
}

fn photo(path: &str) -> Result<Vec<u8>, String> {
    let meta = fs::metadata(path).map_err(|_| "there is no photo at that path")?;
    if !meta.is_file() || meta.len() > MAX_PHOTO {
        return Err("that path is not a photo of at most 64 MB".into());
    }
    fs::read(path).map_err(|_| "the photo cannot be read".into())
}

/// The model input for one photo.
fn prepare(ask: &Ask, taken: Taken, m: img::Img, dir: &Path, meta: &Value) -> Result<Vec<f64>, String> {
    let pte = dir.join("embedder_qat_int8.pte");
    if ask.model == "face" {
        let c = face::crop(&m, &detect::face(&m)?)?;
        let z = embed(&pte, face::SIDE, &[c.chw()])?;
        return face::input(meta, &z[0], ask.about.age, ask.about.female, taken);
    }
    let res = pack::int(meta, "res")?;
    let m = special::prepare(&ask.model, &ask.kind, m, res)?;
    let views: Vec<_> = special::views(&m, &ask.kind).iter().map(img::Img::chw).collect();
    let z = special::aggregate(&embed(&pte, res, &views)?)?;
    let e = special::project(&read(&dir.join("proj.bin"))?, &z)?;
    special::input(&ask.model, &ask.kind, &e, pack::int(meta, "D")?, &ask.about)
}

/// Whether the server states a held-out score for this output.
fn scored(o: &Value) -> bool {
    ["test", "external", "mae"].iter().any(|k| o[*k].is_number())
}

fn round(v: f64) -> f64 {
    (v * 1000.0).round() / 1000.0
}

/// Joins decoded values with the server's scores; an output without a score is only named.
fn report(rec: &Value, meta: &Value, y: &[f64]) -> Result<Value, String> {
    let model = rec["model"].as_str().unwrap_or_default();
    let facts = &rec["facts"];
    let mut values: Vec<(String, Value)> = Vec::new();
    let mut withheld: Vec<String> = Vec::new();
    if model == "face" {
        let taken = Taken(rec["taken_year"].as_f64());
        let list = face::decode(meta, y, rec["age"].as_f64(), taken)?;
        values.extend(list.into_iter().map(|(n, v)| (n.to_string(), v)));
        withheld.extend(["race", "health", "visible conditions"].map(String::from));
    } else {
        for t in special::decode(meta, y, rec["photo_kind"].as_str().unwrap_or_default())? {
            let mut v = Map::new();
            match t.kind.as_str() {
                "binary" => drop(v.insert("probability".into(), round(t.values[0].1).into())),
                "regression" => drop(v.insert("value".into(), round(t.values[0].1).into())),
                _ => {
                    let p = t.values.iter().map(|(k, p)| (k.clone(), round(*p).into())).collect();
                    v.insert("probabilities".into(), Value::Object(p));
                }
            }
            if let Some(e) = t.expected {
                v.insert("expected_level".into(), round(e).into());
            }
            if !t.calibrated {
                v.insert("calibrated".into(), false.into());
            }
            values.push((t.name, v.into()));
        }
    }
    let mut outputs = Vec::new();
    for (name, value) in values {
        let known = facts["outputs"].as_array().into_iter().flatten().find(|o| o["name"] == *name);
        match known.filter(|o| scored(o)) {
            Some(o) => {
                let mut score = json!({"test": o["test"], "external": o["external"], "mean_absolute_error": o["mae"]});
                score.as_object_mut().unwrap().retain(|_, v| !v.is_null());
                let mut out = json!({"name": name, "means": o["means"], "result": value, "score": score});
                if let Some(base) = name.strip_suffix("_type") {
                    out["only_applies_if"] = base.into();
                }
                outputs.push(out);
            }
            None => withheld.push(name),
        }
    }
    let mut all = json!({
        "notice": NOTICE,
        "outputs": outputs,
        "score_metric": facts["metric"],
        "withheld": {"names": withheld, "why": "no test score, or a raw score that means nothing for one photo"},
        "limits": facts["limits"],
    });
    if !facts["scores_cover"].is_null() {
        all["scores_cover"] = facts["scores_cover"].clone();
    }
    Ok(all)
}

/// Name and SHA-256 of each file of a model.
fn pinned(id: &str) -> Result<Vec<(String, String)>, String> {
    let all: Value = serde_json::from_str(PINNED).map_err(|e| e.to_string())?;
    let files = all[id].as_object().ok_or("unknown model")?;
    Ok(files.iter().filter_map(|(n, h)| Some((n.clone(), h.as_str()?.to_string()))).collect())
}

/// Refuses before anything is sent when no output of this photo kind has a score.
fn worth_running(facts: &Value, model: &str, kind: &str) -> Result<(), String> {
    let place = match (model, kind) {
        ("eye", "slit_lamp") => Some("slit lamp"),
        ("eye", _) => Some("camera"),
        _ => None,
    };
    let mut list = facts["outputs"].as_array().into_iter().flatten();
    let any = list.any(|o| scored(o) && place.is_none_or(|p| o["photo"] == p));
    if facts["scores_measured"] == true && any {
        return Ok(());
    }
    Err("no output of this model has a test score for this kind of photo, so it was not run".into())
}

/// Raised when photos are prepared differently, so that no older result answers for the new one.
const PREPARED: u32 = 1;

/// The same for the same photo, answers and model version, so that a repeat is not paid twice.
fn fingerprint(ask: &Ask, photo: &[u8]) -> Result<String, String> {
    let model = pinned(&ask.model)?;
    let about = json!([PREPARED, pack::sha256(photo), model, ask.kind, ask.about.age, ask.about.female, ask.about.site, ask.taken]);
    Ok(pack::sha256(about.to_string().as_bytes()))
}

pub const UNFINISHED: &str = "This computer is linked, but its keys are not set up. To finish, run: polyphemus-mcp setup";

const NO_KEYS: &str = "The server no longer has this computer's keys, and nothing was counted. The user runs: \
                       polyphemus-mcp setup. Then the photo can be analysed again.";

/// The token to redeem `code` with:the one an unanswered try sent, or a new one.
fn kept_try(c: &mut Value, url: &str, code: &str) -> Result<String, String> {
    let mut tries = c["tries"].as_array().cloned().unwrap_or_default();
    let old = tries.iter().find(|t| t["server"] == url && t["code"] == code).and_then(|t| t["token"].as_str());
    if let Some(t) = old {
        return Ok(t.into());
    }
    let token = format!("{}{}", store::random_id()?, store::random_id()?);
    tries.push(json!({"server": url, "code": code, "token": token}));
    let extra = tries.len().saturating_sub(16);
    c["tries"] = tries.split_off(extra).into();
    Ok(token)
}

fn drop_try(c: &mut Value, url: &str, code: &str) {
    if let Some(tries) = c["tries"].as_array_mut() {
        tries.retain(|t| t["server"] != url || t["code"] != code);
    }
}

pub struct App {
    pub store: Store,
}

impl App {
    pub fn api(&self) -> Result<Api, String> {
        let c = self.store.config()?;
        match (c["server"].as_str(), c["token"].as_str()) {
            (Some(s), Some(t)) => Ok(Api::new(s, Some(t))),
            _ => Err("This computer is not linked. The user creates a link code in the Polyphemus app under Account, \
                      then runs: polyphemus-mcp link <server address> <code>"
                .into()),
        }
    }

    pub fn link(&self, url: &str, code: &str, name: &str) -> Result<(), String> {
        let c = self.store.config()?;
        if c["token"].is_string() {
            return Err(if c["keys_id"].is_string() {
                "already linked; run polyphemus-mcp unlink first".into()
            } else {
                UNFINISHED.into()
            });
        }
        let code = &code.to_uppercase().replace([' ', '-'], "");
        // Kept before it is sent: the same code and token again give the same access.
        let token = self.store.edit_config(|c| kept_try(c, url, code))?;
        let r = match Api::new(url, None).redeem(code, name, &token) {
            Ok(r) => r,
            Err(e) if e.code == "bad_code" => {
                self.store.edit_config(|c| Ok(drop_try(c, url, code)))?;
                return Err(e.into());
            }
            Err(e) if e.code == "offline" || e.code == "http" => {
                return Err(format!("{} The code may have been used. To finish, run the same command again.", e.text));
            }
            Err(e) => return Err(e.into()),
        };
        let token = r["token"].as_str().ok_or("the server gave no token")?;
        self.store.edit_config(|c| {
            c["server"] = url.into();
            c["token"] = token.into();
            drop_try(c, url, code);
            Ok(())
        })
    }

    /// Removes this computer from the account, then the keys and the token here.
    pub fn unlink(&self, force: bool, whole_account: bool) -> Result<(), String> {
        let api = self.api()?;
        let told = match api.delete("/v1/account/devices/current") {
            Err(e) if e.code == "unauthorized" => Ok(()),
            // Never on --force alone: the server may have been away when --force was suggested.
            Err(e) if e.code == "last_device" && !whole_account => {
                return Err("Nothing was deleted. This computer is the only device that manages the account, and the \
                            account has no recovery key, so the analyses left on it would be lost. To delete the \
                            account too, run: polyphemus-mcp unlink --delete-account"
                    .into());
            }
            Err(e) if e.code == "last_device" => match api.delete("/v1/account") {
                Err(e) => return Err(format!("Nothing was deleted here. {}", e.text)),
                done => done,
            },
            other => other,
        };
        if let (Err(e), false) = (&told, force) {
            return Err(format!(
                "Nothing was deleted, and the server still lists this computer. {} To delete the keys and the token \
                 here without the server, run: polyphemus-mcp unlink --force. If no other device manages the account \
                 and it has no recovery key, the analyses left on it are then lost.",
                e.text
            ));
        }
        self.store.edit_config(|c| {
            match fs::remove_dir_all(self.store.dir.join("keys")) {
                Err(e) if e.kind() != std::io::ErrorKind::NotFound => {
                    return Err(format!("the keys could not be deleted: {e}"));
                }
                _ => {}
            }
            for k in ["server", "token", "keys_id"] {
                c.as_object_mut().map(|o| o.remove(k));
            }
            Ok(())
        })?;
        told.map_err(|e| format!("Unlinked here, but the server still lists this computer. {}", e.text))
    }

    pub fn keys_ready(&self, me: &Value) -> Result<bool, String> {
        let id = &self.store.config()?["keys_id"];
        let here = self.store.dir.join("keys/secret.key").is_file();
        Ok(me["keys"] == "ready" && id.is_string() && me["keys_id"] == *id && here)
    }

    /// Makes and uploads a key set unless the server already holds the one kept here.
    pub fn setup(&self, say: &dyn Fn(&str)) -> Result<(), String> {
        let api = self.api()?;
        if self.keys_ready(&api.get("/v1/me")?)? {
            return Ok(());
        }
        let manifest = api.get("/v1/models")?;
        let face = self.model(&api, &manifest, "face")?;
        let work = Scratch::new(&self.store)?;
        let (client, server) = (work.dir.join("client"), work.dir.join("server"));
        say("Making keys");
        let hdr = face.join("heads_packed.hdr");
        tool("polyfhe", &[Path::new("keygen"), &hdr, &client, &server, Path::new(SET)], b"")?;
        for (part, file) in [("cc", "cc.bin"), ("mult", "mult.key"), ("rot", "rot.key")] {
            let f = server.join(file);
            let mb = fs::metadata(&f).map_or(0, |m| m.len()) / 1_000_000;
            say(&format!("Uploading public key part {part} ({mb} MB)"));
            api.put_file(&format!("/v1/keys/{part}"), &f)?;
        }
        say("Checking keys");
        let id = store::random_id()?;
        if let Err(e) = api.post(&format!("/v1/keys/commit?set={SET}&id={id}"), b"") {
            // The answer may be lost while the server still checks the keys.
            let end = Instant::now() + Duration::from_secs(300);
            let mut me = api.get("/v1/me");
            while Instant::now() < end && me.as_ref().map_or_else(|e| e.code != "unauthorized", |m| m["committing"] == true) {
                std::thread::sleep(Duration::from_secs(3));
                me = api.get("/v1/me");
            }
            if !me.is_ok_and(|me| me["keys_id"] == id.as_str()) {
                return Err(e.into());
            }
        }
        self.store.edit_config(|c| {
            let keys = self.store.dir.join("keys");
            let _ = fs::remove_dir_all(&keys);
            fs::rename(&client, &keys).map_err(|e| e.to_string())?;
            c["keys_id"] = id.into();
            Ok(())
        })
    }

    /// The local copy of a model's files, which are exactly the pinned ones.
    pub fn model(&self, api: &Api, manifest: &Value, id: &str) -> Result<PathBuf, String> {
        let list = manifest["models"].as_array().ok_or("the server lists no models")?;
        let entry = list.iter().find(|m| m["id"] == id && m["available"] == true).ok_or("the model is not available now")?;
        let dir = self.store.folder(&format!("models/{id}"))?;
        for (name, sha) in pinned(id)? {
            let offered = entry["files"].as_array().into_iter().flatten().find(|f| f["name"] == *name);
            if offered.is_none_or(|f| f["sha256"] != sha.as_str()) {
                return Err(format!("the server's {id} model is not the version this program accepts; update polyphemus-mcp"));
            }
            let path = dir.join(&name);
            if fs::read(&path).is_ok_and(|b| pack::sha256(&b) == sha) {
                continue;
            }
            let bytes = api.bytes(&format!("/v1/models/{id}/{name}"))?;
            if pack::sha256(&bytes) != sha {
                return Err(format!("{name} arrived damaged"));
            }
            self.store.write(&path, &bytes)?;
        }
        let meta = self.meta(&dir)?;
        if id == "face" { face::check(&meta)? } else { special::check(id, &meta)? }
        Ok(dir)
    }

    fn meta(&self, dir: &Path) -> Result<Value, String> {
        serde_json::from_slice(&read(&dir.join("heads_packed.json"))?).map_err(|e| format!("heads_packed.json: {e}"))
    }

    /// A client directory for one model: the shared keys with that model's layout.
    fn client(&self, work: &Path, layout: &str) -> Result<PathBuf, String> {
        let dir = work.join("client");
        let run = || -> std::io::Result<()> {
            fs::create_dir(&dir)?;
            for f in ["cc.bin", "public.key", "secret.key"] {
                symlink(self.store.dir.join("keys").join(f), dir.join(f))?;
            }
            fs::write(dir.join("layout.txt"), layout)
        };
        run().map_err(|e| format!("cannot use the keys: {e}"))?;
        Ok(dir)
    }

    /// The id of a pending result. `cancelled` is asked just before the analysis is spent.
    pub fn submit(&self, ask: &Ask, cancelled: &mut dyn FnMut() -> bool) -> Result<String, String> {
        let (kinds, _) = special::kinds(&ask.model);
        if !MODELS.contains(&ask.model.as_str()) || !kinds.contains(&ask.kind.as_str()) {
            return Err(format!("photo_kind for {} must be one of: {}", ask.model, kinds.join(", ")));
        }
        if ask.about.age.is_some_and(|a| !(0.0..=120.0).contains(&a)) {
            return Err("age must be between 0 and 120".into());
        }
        let today = date(now() as i64 / 86_400);
        let bytes = photo(&ask.path)?;
        let print = fingerprint(ask, &bytes)?;
        if !ask.again {
            let same = |r: &Value| r["print"] == print.as_str() && r["state"] != "failed";
            if let Some((id, _)) = self.store.results()?.into_iter().find(|(_, r)| same(r)) {
                return Ok(id);
            }
        }
        let (m, exif) = img::decode(&bytes)?;
        let taken = match &ask.taken {
            Some(t) => Taken::parse(t, today)?,
            None => Taken::from_exif(exif.as_deref(), today),
        };
        let api = self.api()?;
        let me = api.get("/v1/me")?;
        if me["jobs_left"].as_i64().unwrap_or(0) < 1 {
            return Err("no analyses are left for this computer; the user can add an invite code in the app, or \
                        unlink this computer and link it again with a higher limit"
                .into());
        }
        if !self.keys_ready(&me)? {
            return Err("the keys are not set up; the user runs: polyphemus-mcp setup".into());
        }
        let facts = api.tool("model_details", json!({"model": ask.model}))?;
        worth_running(&facts, &ask.model, &ask.kind)?;
        let dir = self.model(&api, &api.get("/v1/models")?, &ask.model)?;
        let meta = self.meta(&dir)?;
        let x = prepare(ask, taken, m, &dir, &meta)?;

        let layout = String::from_utf8(read(&dir.join("heads_packed.hdr"))?).map_err(|e| e.to_string())?;
        let work = Scratch::new(&self.store)?;
        let client = self.client(&work.dir, &layout)?;
        let (plain, ct) = (work.dir.join("x.bin"), work.dir.join("in.ct"));
        self.store.write(&plain, &doubles(&x))?;
        let mut args = vec![Path::new("encrypt"), &client, &plain, &ct];
        let contract = meta["contract"].as_str();
        if let Some(c) = contract {
            args.push(Path::new(c));
        }
        tool("polyfhe", &args, b"")?;
        let sha = pack::sha256(&read(&dir.join("heads_packed.json"))?);
        let ct = read(&ct)?;
        if cancelled() {
            return Err("cancelled before it was sent".into());
        }
        let job = api.post(&format!("/v1/jobs?model={}&pack={sha}", ask.model), &ct).map_err(|e| match e.code.as_str() {
            "offline" | "http" => format!("{} The analysis may have been counted: check analyses_left before trying again.", e.text),
            _ => e.into(),
        })?;
        let job = job["id"].as_str().filter(|j| store::is_id(j)).ok_or("the server gave no job id")?;
        let id = store::random_id()?;
        // With its own layout and metadata, a pending result outlives an update of the model.
        self.store.save_result(&id, &json!({
            "at": now(), "state": "pending", "job": job, "model": ask.model, "photo_kind": ask.kind, "print": print, "layout": layout,
            "keys_id": me["keys_id"], "meta": meta, "age": ask.about.age, "taken_year": taken.0, "facts": facts, "shared": false,
        }))?;
        Ok(id)
    }

    /// Ends a pending result; one that another process ended meanwhile stays as it is.
    fn settle(&self, id: &str, f: impl FnOnce(&mut Value)) -> Result<Value, String> {
        self.store.edit_result(id, |r| {
            if r["state"] == "pending" {
                f(r);
                r.as_object_mut().map(|o| ["layout", "meta"].map(|k| o.remove(k)));
            }
        })
    }

    fn failed(&self, id: &str, why: &str) -> Result<Value, String> {
        self.settle(id, |r| {
            r["state"] = "failed".into();
            r["problem"] = why.into();
        })
    }

    /// Deletes a result here and, while it is pending, its job on the server.
    pub fn forget(&self, id: &str) -> Result<(), String> {
        let rec = self.store.result(id)?;
        self.store.delete_result(id)?;
        let (true, Some(job), Ok(api)) = (rec["state"] == "pending", rec["job"].as_str(), self.api()) else { return Ok(()) };
        match api.delete(&format!("/v1/jobs/{job}")) {
            Err(e) if e.code != "not_found" && e.code != "unauthorized" => {
                Err(format!("Deleted here. The server keeps the encrypted result for up to a day. {}", e.text))
            }
            _ => Ok(()),
        }
    }

    /// Waits up to `limit` for a pending result, then decrypts and decodes it here.
    pub fn finish(&self, id: &str, limit: Duration) -> Result<Value, String> {
        let rec = self.store.result(id)?;
        if rec["state"] != "pending" {
            return Ok(rec);
        }
        let api = self.api()?;
        let job = rec["job"].as_str().unwrap_or_default().to_string();
        let end = Instant::now() + limit;
        loop {
            let left = end.saturating_duration_since(Instant::now()).as_secs().min(25);
            let asked = Instant::now();
            let s = match api.get(&format!("/v1/jobs/{job}?wait={left}")) {
                Err(e) if e.code == "not_found" => return self.failed(id, GONE),
                other => other?,
            };
            match s["state"].as_str() {
                Some("done") => break,
                Some("failed") if s["error"] == "no_keyset" => {
                    // The account still calls these keys ready, so `setup` has to be told.
                    self.store.edit_config(|c| {
                        if c["keys_id"] == rec["keys_id"] {
                            c.as_object_mut().map(|o| o.remove("keys_id"));
                        }
                        Ok(())
                    })?;
                    return self.failed(id, NO_KEYS);
                }
                Some("failed") => return self.failed(id, s["message"].as_str().unwrap_or_default()),
                _ if Instant::now() >= end => return self.store.result(id),
                _ if asked.elapsed() < Duration::from_secs(2) => std::thread::sleep(Duration::from_secs(2)),
                _ => {}
            }
        }
        let bytes = match api.bytes(&format!("/v1/jobs/{job}/result")) {
            Err(e) if e.code == "not_found" => return self.failed(id, GONE),
            other => other?,
        };
        let meta = &rec["meta"];
        let work = Scratch::new(&self.store)?;
        let client = self.client(&work.dir, rec["layout"].as_str().ok_or("the result's record is damaged")?)?;
        let (ct, plain) = (work.dir.join("out.ct"), work.dir.join("y.bin"));
        self.store.write(&ct, &bytes)?;
        tool("polyfhe", &[Path::new("decrypt"), &client, &ct, &plain], b"")?;
        let y: Vec<f64> = read(&plain)?.chunks_exact(8).map(|b| f64::from_le_bytes(b.try_into().unwrap())).collect();
        if y.len() != pack::int(meta, "O")? || y.iter().any(|v| !v.is_finite()) {
            return Err("the decrypted result is not usable".into());
        }
        // Another try would read the same values, so an error here is final.
        let report = match report(&rec, meta, &y) {
            Ok(r) => r,
            Err(e) => return self.failed(id, &e),
        };
        let rec = self.settle(id, |r| {
            r["report"] = report;
            r["state"] = "done".into();
        })?;
        let _ = api.delete(&format!("/v1/jobs/{job}"));
        Ok(rec)
    }

    pub fn share_always(&self) -> Result<bool, String> {
        Ok(self.store.config()?["share"] == "always")
    }

    pub fn set_shared(&self, id: &str) -> Result<(), String> {
        self.store.edit_result(id, |r| r["shared"] = true.into()).map(drop)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn civil_dates() {
        assert_eq!(date(0), (1970, 1, 1));
        assert_eq!(date(11_016), (2000, 2, 29));
        assert_eq!(date(20_454), (2026, 1, 1));
    }

    #[test]
    fn every_model_is_pinned() {
        for id in MODELS {
            let files = pinned(id).unwrap();
            assert_eq!(files.len(), if id == "face" { 3 } else { 4 });
            assert!(files.iter().all(|(_, h)| h.len() == 64));
        }
    }

    #[test]
    fn another_code_leaves_an_unanswered_one_its_token() {
        let mut c = json!({});
        let first = kept_try(&mut c, "https://a", "123456").unwrap();
        assert_eq!(first.len(), 64);
        let typo = kept_try(&mut c, "https://a", "123457").unwrap();
        drop_try(&mut c, "https://a", "123457");
        assert_eq!(kept_try(&mut c, "https://a", "123456").unwrap(), first);
        assert_ne!(kept_try(&mut c, "https://a", "123457").unwrap(), typo);
        assert_ne!(kept_try(&mut c, "https://b", "123456").unwrap(), first, "another server got the token");
    }

    #[test]
    fn a_repeated_photo_finds_its_first_result() {
        let t = tempfile::tempdir().unwrap();
        let app = App { store: Store::at(t.path().join("h")).unwrap() };
        let path = t.path().join("p.png");
        fs::write(&path, b"not a photo").unwrap();
        let ask = |age, again| Ask {
            path: path.to_str().unwrap().into(),
            model: "skin".into(),
            kind: "clinical".into(),
            about: About { age, female: None, site: None },
            taken: None,
            again,
        };
        let id = store::random_id().unwrap();
        let print = fingerprint(&ask(Some(40.0), false), b"not a photo").unwrap();
        app.store.save_result(&id, &json!({"state": "done", "print": print})).unwrap();
        let mut never = || false;
        assert_eq!(app.submit(&ask(Some(40.0), false), &mut never).unwrap(), id);
        assert!(app.submit(&ask(Some(41.0), false), &mut never).is_err(), "other answers are another analysis");
        assert!(app.submit(&ask(Some(40.0), true), &mut never).is_err(), "asked for again");
        app.store.edit_result(&id, |r| r["state"] = "failed".into()).unwrap();
        assert!(app.submit(&ask(Some(40.0), false), &mut never).is_err(), "a failure is no result");
    }

    #[test]
    fn a_settled_result_is_not_overwritten() {
        let t = tempfile::tempdir().unwrap();
        let app = App { store: Store::at(t.path().join("h")).unwrap() };
        let id = store::random_id().unwrap();
        app.store.save_result(&id, &json!({"state": "pending", "shared": false, "meta": 1, "layout": "x"})).unwrap();
        app.set_shared(&id).unwrap();
        let done = app.settle(&id, |r| r["state"] = "done".into()).unwrap();
        assert!(done["shared"] == true && done.get("meta").is_none() && done.get("layout").is_none());
        assert_eq!(app.failed(&id, "gone").unwrap(), done);
        app.forget(&id).unwrap();
        assert!(app.failed(&id, "gone").is_err() && app.store.results().unwrap().is_empty());
    }

    #[test]
    fn a_model_without_scores_is_not_run() {
        let eye = json!({"scores_measured": true, "outputs": [
            {"name": "cataract", "photo": "slit lamp", "test": 0.9}, {"name": "anemia", "photo": "camera"}]});
        assert!(worth_running(&eye, "eye", "slit_lamp").is_ok());
        assert!(worth_running(&eye, "eye", "external").is_err());
        let old = json!({"scores_measured": false, "outputs": [{"name": "dx", "test": 0.9}]});
        assert!(worth_running(&old, "skin", "clinical").is_err());
    }
}
