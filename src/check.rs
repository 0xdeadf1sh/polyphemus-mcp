//! Checks against files outside this crate; run with `cargo test -- --ignored`.

use std::path::{Path, PathBuf};

use serde_json::Value;

use crate::{detect, face, img, pack, special};

fn json(p: &Path) -> Value {
    serde_json::from_slice(&std::fs::read(p).unwrap()).unwrap()
}

fn nums(v: &Value) -> Vec<f64> {
    v.as_array().unwrap().iter().map(|n| n.as_f64().unwrap()).collect()
}

/// `$REFERENCE/<model>`: a model pack with its `check_ref.json`, from views to decoded values.
#[test]
#[ignore = "needs $REFERENCE"]
fn specialist_rows_match_the_reference() {
    let packs = PathBuf::from(std::env::var("REFERENCE").unwrap());
    for id in ["fundus", "eye", "skin", "tongue"] {
        let files = packs.join(id);
        let meta = json(&files.join("heads_packed.json"));
        special::check(id, &meta).unwrap();
        let proj = std::fs::read(files.join("proj.bin")).unwrap();
        let rows = json(&files.join("check_ref.json"));
        for r in rows["rows"].as_array().unwrap() {
            let views: Vec<Vec<f32>> = r["z_views"].as_array().unwrap().iter().map(|z| nums(z).iter().map(|v| *v as f32).collect()).collect();
            let kind = r["token"].as_str().unwrap();
            let raw = &r["metadata_raw"];
            let site = raw["site"].as_str().map(|s| s.to_lowercase().replace(" and ", " ").replace(' ', "_"));
            let site = site.and_then(|s| special::SITES.iter().find(|t| s.starts_with(*t)));
            let about = special::About {
                age: raw["age"].as_f64(),
                female: raw["sex"].as_str().map(|s| s == "F"),
                site: site.map(|s| s.to_string()),
            };
            let e = special::project(&proj, &special::aggregate(&views).unwrap()).unwrap();
            let x = special::input(id, kind, &e, pack::int(&meta, "D").unwrap(), &about).unwrap();
            let off = x.iter().zip(nums(&r["x"])).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
            assert!(off < 1e-6, "{id} {kind}: input off by {off}");
            let mut seen = 0;
            for t in special::decode(&meta, &nums(&r["y_packed"]), kind).unwrap() {
                let want = &r["decoded"][&t.name];
                let want = if want["value"].is_number() { vec![want["value"].as_f64().unwrap()] } else { nums(&want["probs"]) };
                assert_eq!(want.len(), t.values.len(), "{id} {}", t.name);
                t.values.iter().zip(want).for_each(|((_, a), b)| assert!((a - b).abs() < 1e-9, "{id} {}", t.name));
                seen += 1;
            }
            assert_eq!(seen, r["decoded"].as_object().unwrap().values().filter(|v| !v.is_null()).count(), "{id} {kind}");
        }
    }
}

/// Writes what each photo in `$PHOTOS` becomes, for `tools/parity.py` to compare.
#[test]
#[ignore = "run by tools/parity.py"]
fn write_prepared_photos() {
    let dir = PathBuf::from(std::env::var("PHOTOS").unwrap());
    let out = dir.join("out");
    std::fs::create_dir_all(&out).unwrap();
    for f in std::fs::read_dir(&dir).unwrap().flatten().filter(|f| f.path().is_file()) {
        let name = f.file_name().to_string_lossy().into_owned();
        let Ok((m, _)) = img::decode(&std::fs::read(f.path()).unwrap()) else { continue };
        let save = |tag: &str, m: &img::Img| {
            let flat: Vec<u8> = m.px.iter().flatten().copied().collect();
            std::fs::write(out.join(format!("{name}.{tag}.rgb")), flat).unwrap();
        };
        for (id, kind, res) in [("fundus", "all", 448), ("eye", "external", 384), ("skin", "dermoscopic", 384), ("skin", "clinical", 384)] {
            save(&format!("{id}-{kind}"), &special::prepare(id, kind, m.clone(), res).unwrap());
        }
        match detect::face(&m) {
            Ok(p) => {
                let [a, b] = p.eyes;
                let [c, d] = p.mouth;
                std::fs::write(out.join(format!("{name}.points")), format!("{} {} {} {} {} {} {} {}", a.0, a.1, b.0, b.1, c.0, c.1, d.0, d.1)).unwrap();
                save("face", &face::crop(&m, &p).unwrap());
            }
            Err(e) => println!("{name}: {e}"),
        }
    }
}
