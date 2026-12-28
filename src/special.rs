//! Preparation, input vector and decoding of the fundus, eye, skin and tongue models.

use serde_json::Value;

use crate::img::{self, Img};
use crate::pack::{self, sigmoid, softmax};

pub const SITES: [&str; 6] = ["acral", "genital_oral", "head_neck", "upper", "lower", "trunk"];
const ROTATABLE: [&str; 3] = ["dermoscopic", "clinical", "tbp"];
const VIEWS: &str = "id,hflip,+rotatable:vflip,rot180;mean;l2";

/// What a model is given besides the photo.
#[derive(Clone, Debug, Default)]
pub struct About {
    pub age: Option<f64>,
    pub female: Option<bool>,
    pub site: Option<String>,
}

pub struct Task {
    pub name: String,
    pub kind: String,
    pub values: Vec<(String, f64)>,
    pub expected: Option<f64>,
    pub calibrated: bool,
}

/// Photo kinds of a model, with the index of their first input slot.
pub fn kinds(model: &str) -> (&'static [&'static str], Option<usize>) {
    match model {
        "eye" => (&["external", "slit_lamp"], Some(126)),
        "skin" => (&["dermoscopic", "clinical", "tbp"], Some(115)),
        _ => (&["all"], None),
    }
}

/// cv2 `COLOR_RGB2GRAY` in its fixed point.
fn grey(m: &Img) -> Vec<u8> {
    m.px.iter().map(|p| ((p[0] as u32 * 4899 + p[1] as u32 * 9617 + p[2] as u32 * 1868 + 8192) >> 14) as u8).collect()
}

/// `numpy.percentile(v, 99)`.
fn p99(v: &[u8]) -> f64 {
    let mut s = v.to_vec();
    s.sort_unstable();
    let pos = (s.len() - 1) as f64 * 0.99;
    let lo = pos.floor() as usize;
    let hi = (lo + 1).min(s.len() - 1);
    s[lo] as f64 + (s[hi] as f64 - s[lo] as f64) * (pos - lo as f64)
}

struct Blob {
    x: usize,
    y: usize,
    w: usize,
    h: usize,
    area: usize,
}

fn largest(mask: &[bool], w: usize, h: usize) -> Option<Blob> {
    let mut seen = vec![false; mask.len()];
    let mut best: Option<Blob> = None;
    for start in 0..mask.len() {
        if !mask[start] || seen[start] {
            continue;
        }
        seen[start] = true;
        let mut stack = vec![start];
        let (mut x0, mut y0, mut x1, mut y1, mut n) = (w, h, 0, 0, 0);
        while let Some(p) = stack.pop() {
            let (px, py) = (p % w, p / w);
            n += 1;
            (x0, y0, x1, y1) = (x0.min(px), y0.min(py), x1.max(px), y1.max(py));
            for ny in py.saturating_sub(1)..=(py + 1).min(h - 1) {
                for nx in px.saturating_sub(1)..=(px + 1).min(w - 1) {
                    let q = ny * w + nx;
                    if mask[q] && !seen[q] {
                        seen[q] = true;
                        stack.push(q);
                    }
                }
            }
        }
        if best.as_ref().is_none_or(|b| n > b.area) {
            best = Some(Blob { x: x0, y: y0, w: x1 - x0 + 1, h: y1 - y0 + 1, area: n });
        }
    }
    best
}

fn round(v: f64) -> usize {
    (v.round_ties_even() as usize).max(1)
}

/// The largest component brighter than `floor` and `share` of p99, at longer side 256.
fn lit(g: &[u8], w: usize, h: usize, floor: f64, share: f64) -> Option<Blob> {
    let f = 256.0 / w.max(h) as f64;
    let (nw, nh) = (round(w as f64 * f), round(h as f64 * f));
    let src = Img { w, h, px: g.iter().map(|v| [*v; 3]).collect() };
    let small = if f < 1.0 { img::area(&src, nw, nh) } else { img::linear(&src, nw, nh) };
    let g: Vec<u8> = small.px.iter().map(|p| p[0]).collect();
    let t = floor.max(share * p99(&g));
    largest(&g.iter().map(|v| *v as f64 > t).collect::<Vec<_>>(), nw, nh)
}

fn fundus_crop(m: Img) -> Img {
    let Some(b) = lit(&grey(&m), m.w, m.h, 10.0, 0.08) else { return m };
    let s = m.w.max(m.h) as f64 / 256.0;
    let x0 = ((b.x as f64 * s) as usize).min(m.w - 1);
    let y0 = ((b.y as f64 * s) as usize).min(m.h - 1);
    let x1 = (((b.x + b.w) as f64 * s).ceil() as usize).clamp(x0 + 1, m.w);
    let y1 = (((b.y + b.h) as f64 * s).ceil() as usize).clamp(y0 + 1, m.h);
    let c = m.crop(x0, y0, x1, y1);
    let side = c.w.max(c.h);
    let (ox, oy) = ((side - c.w) / 2, (side - c.h) / 2);
    let mut out = Img::new(side, side);
    for y in 0..c.h {
        out.px[(y + oy) * side + ox..][..c.w].copy_from_slice(&c.px[y * c.w..][..c.w]);
    }
    out
}

fn dermoscopic_crop(m: Img) -> Img {
    let g = grey(&m);
    let b = ((0.03 * m.w.min(m.h) as f64) as usize).max(2);
    let (mut dark, mut total) = (0usize, 0usize);
    for y in 0..m.h {
        for x in 0..m.w {
            let n = usize::from(y < b) + usize::from(y + b >= m.h) + usize::from(x < b) + usize::from(x + b >= m.w);
            total += n;
            if g[y * m.w + x] < 25 {
                dark += n;
            }
        }
    }
    if (dark as f64) < 0.6 * total as f64 {
        return m;
    }
    let Some(b) = lit(&g, m.w, m.h, 25.0, 0.15) else { return m };
    let s = 256.0 / m.w.max(m.h) as f64;
    let x0 = ((b.x as f64 / s) as usize).min(m.w - 1);
    let y0 = ((b.y as f64 / s) as usize).min(m.h - 1);
    let x1 = (((b.x + b.w) as f64 / s).ceil() as usize).min(m.w);
    let y1 = (((b.y + b.h) as f64 / s).ceil() as usize).min(m.h);
    if x1 <= x0 || y1 <= y0 {
        return m;
    }
    let (w, h) = ((x1 - x0) as f64, (y1 - y0) as f64);
    let fill = b.area as f64 / (b.w * b.h) as f64;
    let round_enough = (0.9..=1.1).contains(&(w / h)) && (0.7..=0.9).contains(&fill);
    if w * h / (m.w * m.h) as f64 >= 0.2 && round_enough {
        m.crop(x0, y0, x1, y1)
    } else {
        m
    }
}

fn center_square(m: Img) -> Img {
    let side = m.w.min(m.h);
    let (x, y) = ((m.w - side) / 2, (m.h - side) / 2);
    m.crop(x, y, x + side, y + side)
}

/// Crop, resize and one JPEG pass, as the training photos were prepared.
pub fn prepare(model: &str, kind: &str, m: Img, res: usize) -> Result<Img, String> {
    let m = match (model, kind) {
        ("fundus", _) => fundus_crop(m),
        ("tongue", _) => center_square(m),
        ("skin", "dermoscopic") => dermoscopic_crop(m),
        _ => m,
    };
    let side = if model == "fundus" { m.w.max(m.h) } else { m.w.min(m.h) };
    let m = if side > 512 {
        let f = 512.0 / side as f64;
        img::area(&m, round(m.w as f64 * f), round(m.h as f64 * f))
    } else {
        m
    };
    Ok(img::pil_bicubic(&m.jpeg_round_trip()?, res, res))
}

pub fn views(m: &Img, kind: &str) -> Vec<Img> {
    let h = m.flip_h();
    if ROTATABLE.contains(&kind) {
        vec![m.clone(), h.clone(), m.flip_v(), h.flip_v()]
    } else {
        vec![m.clone(), h.clone(), m.clone(), h]
    }
}

/// Mean of the view embeddings at unit length.
pub fn aggregate(views: &[Vec<f32>]) -> Result<Vec<f64>, String> {
    let n = views.len() as f64;
    let mut z: Vec<f64> = (0..views[0].len()).map(|i| views.iter().map(|v| v[i] as f64).sum::<f64>() / n).collect();
    let norm = z.iter().map(|v| v * v).sum::<f64>().sqrt();
    if norm.is_nan() || norm < 1e-6 {
        return Err("the embedding is empty".into());
    }
    z.iter_mut().for_each(|v| *v /= norm);
    Ok(z)
}

/// `proj.bin`: mean (256 float64), then V (256 x k, row-major).
pub fn project(bin: &[u8], z: &[f64]) -> Result<Vec<f64>, String> {
    let d = z.len();
    let n = bin.len() / 8;
    if !bin.len().is_multiple_of(8) || n <= d || !(n - d).is_multiple_of(d) {
        return Err("proj.bin has the wrong size".into());
    }
    let v: Vec<f64> = bin.chunks_exact(8).map(|b| f64::from_le_bytes(b.try_into().unwrap())).collect();
    let k = (n - d) / d;
    Ok((0..k).map(|j| (0..d).map(|i| (z[i] - v[i]) * v[d + i * k + j]).sum()).collect())
}

fn range(v: &Value) -> Option<(usize, usize)> {
    Some((v[0].as_u64()? as usize, v[1].as_u64()? as usize))
}

/// Refuses a pack whose layout is not the one `input` and `prepare` write.
pub fn check(model: &str, meta: &Value) -> Result<(), String> {
    let (tokens, slot) = kinds(model);
    let tokens: &[&str] = if slot.is_some() { tokens } else { &[] };
    let k = pack::int(meta, "d_embed")?;
    let d = pack::int(meta, "D")?;
    let fields: Vec<String> = if model == "skin" {
        let base = ["age_z", "age_known", "sex_m", "sex_f"].map(String::from);
        base.into_iter().chain(SITES.iter().map(|s| format!("site_{s}"))).collect()
    } else {
        Vec::new()
    };
    let i = &meta["inputs"];
    let m0 = slot.unwrap_or(k);
    let d0 = m0 + tokens.len();
    let rot: Vec<&str> = tokens.iter().copied().filter(|t| ROTATABLE.contains(t)).collect();
    let same = |v: &Value, want: &[&str]| pack::strings(v).is_some_and(|got| got == want);
    let turns = pack::strings(&meta["tta"]["rotatable_modalities"]);
    let ok = m0 == k
        && range(&i["embedding"]) == Some((0, k))
        && same(&i["modality_one_hot"]["order"], tokens)
        && range(&i["modality_one_hot"]["range"]) == Some((m0, d0))
        && same(&i["metadata"]["order"], &fields.iter().map(String::as_str).collect::<Vec<_>>())
        && range(&i["metadata"]["range"]) == Some((d0, d0 + fields.len()))
        && d0 + fields.len() == d
        && meta["tta"]["use"] == true
        && meta["tta"]["views"] == VIEWS
        && turns.is_some_and(|t| t.len() == rot.len() && rot.iter().all(|r| t.contains(r)));
    if ok { Ok(()) } else { Err(format!("the {model} model has a layout this version does not know")) }
}

pub fn input(model: &str, kind: &str, e: &[f64], d: usize, about: &About) -> Result<Vec<f64>, String> {
    let mut x = vec![0.0; d];
    x[..e.len()].copy_from_slice(e);
    let (tokens, slot) = kinds(model);
    let at = tokens.iter().position(|t| *t == kind).ok_or("unknown photo kind")?;
    let Some(slot) = slot else { return Ok(x) };
    x[slot + at] = 1.0;
    if model == "skin" {
        let b = slot + tokens.len();
        if let Some(a) = about.age {
            x[b] = ((a - 55.0) / 16.0).clamp(-3.0, 3.0);
            x[b + 1] = 1.0;
        }
        if let Some(f) = about.female {
            x[b + if f { 3 } else { 2 }] = 1.0;
        }
        if let Some(s) = &about.site {
            x[b + 4 + SITES.iter().position(|t| t == s).ok_or("unknown body site")?] = 1.0;
        }
    }
    Ok(x)
}

/// Decodes the tasks the output mask of `kind` shows.
pub fn decode(meta: &Value, y: &[f64], kind: &str) -> Result<Vec<Task>, String> {
    let shown = pack::strings(&meta["output_masks"][kind]).ok_or("the model has no output mask for this photo")?;
    let outputs = meta["outputs"].as_object().ok_or("the model names no outputs")?;
    let mut tasks = Vec::new();
    for name in shown {
        let t = outputs.get(name).ok_or("the output mask names an unknown output")?;
        let (a, b) = range(&t["slice"]).filter(|(a, b)| a < b && *b <= y.len()).ok_or("bad output slice")?;
        let l = &y[a..b];
        let p = &meta["calibration"]["params"][name];
        let cal = if p[kind].is_null() { &p["all"] } else { &p[kind] };
        let num = |v: &Value| v.as_f64().ok_or_else(|| format!("{name}: no calibration"));
        let task = match t["kind"].as_str().unwrap_or_default() {
            "regression" => {
                let v = l[0] * num(&t["sd"])? + num(&t["mean"])?;
                Task { name: name.into(), kind: "regression".into(), values: vec![(name.into(), v)], expected: None, calibrated: false }
            }
            "categorical" => {
                let temp = num(&cal[0])?;
                let classes = pack::strings(&t["classes"]).filter(|c| c.len() == l.len()).ok_or("bad class list")?;
                let p = softmax(&l.iter().map(|v| v / temp).collect::<Vec<_>>());
                let values = classes.into_iter().map(String::from).zip(p).collect();
                Task { name: name.into(), kind: "categorical".into(), values, expected: None, calibrated: temp != 1.0 }
            }
            k @ ("binary" | "ordinal") => {
                let (mut p, mut fitted) = (Vec::new(), false);
                for (i, v) in l.iter().enumerate() {
                    let (a, b) = (num(&cal[i][0])?, num(&cal[i][1])?);
                    fitted |= a != 1.0 || b != 0.0;
                    p.push(sigmoid(a * v + b));
                }
                let ordinal = k == "ordinal";
                if ordinal {
                    (1..p.len()).for_each(|i| p[i] = p[i].min(p[i - 1]));
                }
                let expected = ordinal.then(|| p.iter().sum());
                let label = |i: usize| if ordinal { format!("at least {}", i + 1) } else { name.to_string() };
                let values = p.into_iter().enumerate().map(|(i, v)| (label(i), v)).collect();
                Task { name: name.into(), kind: k.into(), values, expected, calibrated: fitted }
            }
            _ => return Err(format!("{name}: unknown kind of output")),
        };
        tasks.push(task);
    }
    Ok(tasks)
}
