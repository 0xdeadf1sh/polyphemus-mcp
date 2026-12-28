//! Face landmarks from YuNet (`assets/yunet/`), in place of SCRFD, which the training used.

use std::io::Cursor;

use tract_onnx::prelude::*;

use crate::img::{self, Img};

const MODEL: &[u8] = include_bytes!("../assets/yunet/face_detection_yunet_2023mar.onnx");
const CANVAS: usize = 640;
/// A face that fills 640 px is too large for the detector, so smaller copies are read too.
const SIDES: [usize; 3] = [640, 320, 160];
const MIN_SCORE: f64 = 0.6;
const FACE_PX: f64 = 220.0;
/// A face below this part of the largest one's area is background.
const SMALLER: f64 = 0.25;
/// Upright test portraits reach 0.90 on their own crop, even at 15 pixels between the eyes.
const CLEAR_SCORE: f64 = 0.85;
const TURN_MARGIN: f64 = 0.02;
/// The detector reports at most about 25 degrees, whatever the tilt.
const MAX_TILT: f64 = 19.0;
const UNCLEAR: &str = "the face in the photo could not be read clearly; crop the photo to it";

/// Each pair is ordered by x.
#[derive(Clone, Debug)]
pub struct Points {
    pub eyes: [(f64, f64); 2],
    pub mouth: [(f64, f64); 2],
}

impl Points {
    /// Of the line between the eyes, in degrees.
    fn tilt(&self) -> f64 {
        let [a, b] = self.eyes;
        (b.1 - a.1).atan2(b.0 - a.0).to_degrees()
    }
}

#[derive(Clone)]
struct Face {
    score: f64,
    rect: [f64; 4],
    points: Points,
}

impl Face {
    fn area(&self) -> f64 {
        self.rect[2] * self.rect[3]
    }

    fn overlap(&self, o: &Face) -> f64 {
        let side = |i: usize| {
            let (a, b) = (self.rect[i], o.rect[i]);
            ((a + self.rect[i + 2]).min(b + o.rect[i + 2]) - a.max(b)).max(0.0)
        };
        side(0) * side(1) / self.area().min(o.area())
    }

    fn center(&self) -> (f64, f64) {
        (self.rect[0] + self.rect[2] / 2.0, self.rect[1] + self.rect[3] / 2.0)
    }

    /// Whether both are the same face: about one size, and centres close for it.
    fn same(&self, o: &Face) -> bool {
        let (a, b) = (self.center(), o.center());
        let ratio = self.area() / o.area();
        let near = (a.0 - b.0).hypot(a.1 - b.1) < 0.4 * self.rect[2].max(self.rect[3]);
        near && ratio > SMALLER && ratio < 1.0 / SMALLER
    }
}

fn by_x(a: (f64, f64), b: (f64, f64)) -> [(f64, f64); 2] {
    if a.0 <= b.0 { [a, b] } else { [b, a] }
}

type Plan = TypedRunnableModel<TypedModel>;

fn scan(m: &Img, f: f64, model: &Plan, names: &[String]) -> TractResult<Vec<Face>> {
    let at = |n: usize| ((n as f64 * f).round() as usize).clamp(1, CANVAS);
    let (w, h) = (at(m.w), at(m.h));
    let small = if f < 1.0 { img::area(m, w, h) } else { img::linear(m, w, h) };
    let x = tract_ndarray::Array4::from_shape_fn((1, 3, CANVAS, CANVAS), |(_, c, y, x)| {
        if x < w && y < h { small.px[y * w + x][2 - c] as f32 } else { 0.0 }
    });
    let out = model.run(tvec!(Tensor::from(x).into()))?;
    let get = |name: String| -> TractResult<&[f32]> {
        let i = names.iter().position(|o| *o == name).ok_or_else(|| TractError::msg(format!("no output {name}")))?;
        out[i].as_slice::<f32>()
    };
    let (sx, sy) = (m.w as f64 / w as f64, m.h as f64 / h as f64);
    let mut faces = Vec::new();
    for stride in [8usize, 16, 32] {
        let (cls, obj) = (get(format!("cls_{stride}"))?, get(format!("obj_{stride}"))?);
        let (bbox, kps) = (get(format!("bbox_{stride}"))?, get(format!("kps_{stride}"))?);
        let cols = CANVAS / stride;
        for i in 0..cols * cols {
            let score = (cls[i].clamp(0.0, 1.0) as f64 * obj[i].clamp(0.0, 1.0) as f64).sqrt();
            if score < MIN_SCORE {
                continue;
            }
            let (c, r, s) = ((i % cols) as f64, (i / cols) as f64, stride as f64);
            let b = |k: usize| bbox[i * 4 + k] as f64;
            let (bw, bh) = (b(2).exp() * s, b(3).exp() * s);
            let k = |n: usize| kps[i * 10 + n] as f64;
            let p = |n: usize| ((k(2 * n) + c) * s * sx, (k(2 * n + 1) + r) * s * sy);
            let (x, y) = ((c + b(0)) * s - bw / 2.0, (r + b(1)) * s - bh / 2.0);
            faces.push(Face {
                score,
                rect: [x * sx, y * sy, bw * sx, bh * sy],
                points: Points { eyes: by_x(p(0), p(1)), mouth: by_x(p(3), p(4)) },
            });
        }
    }
    Ok(faces)
}

/// Score-weighted mean landmarks of the detections around the best one.
fn blend(faces: &[Face]) -> Option<Points> {
    let best = faces.iter().max_by(|a, b| a.score.total_cmp(&b.score))?;
    let (c, reach) = (best.center(), 0.3 * best.rect[2].max(best.rect[3]));
    let near: Vec<&Face> = faces.iter().filter(|f| {
        let o = f.center();
        (o.0 - c.0).hypot(o.1 - c.1) < reach
    }).collect();
    let sum: f64 = near.iter().map(|f| f.score).sum();
    let mean = |g: &dyn Fn(&Points) -> (f64, f64)| {
        let part = |h: &dyn Fn((f64, f64)) -> f64| near.iter().map(|f| f.score * h(g(&f.points))).sum::<f64>() / sum;
        (part(&|p| p.0), part(&|p| p.1))
    };
    Some(Points { eyes: [mean(&|p| p.eyes[0]), mean(&|p| p.eyes[1])], mouth: [mean(&|p| p.mouth[0]), mean(&|p| p.mouth[1])] })
}

/// Reads the landmarks again on a crop in which the face has the size the detector places best.
fn refine(m: &Img, face: &Face, model: &Plan, names: &[String]) -> TractResult<Result<Points, String>> {
    let [x, y, w, h] = face.rect;
    let size = w.max(h);
    let edge = |v: f64, n: usize| v.clamp(0.0, n as f64) as usize;
    let (cx, cy) = (x + w / 2.0, y + h / 2.0);
    let (x0, y0) = (edge(cx - size, m.w), edge(cy - size, m.h));
    let (x1, y1) = (edge(cx + size, m.w), edge(cy + size, m.h));
    if x1 <= x0 || y1 <= y0 {
        return Ok(Err(UNCLEAR.into()));
    }
    let back = |p: (f64, f64)| (p.0 + x0 as f64, p.1 + y0 as f64);
    let crop = m.crop(x0, y0, x1, y1);
    let mut found = scan(&crop, FACE_PX / size, model, names)?;
    for f in &mut found {
        (f.rect[0], f.rect[1]) = back((f.rect[0], f.rect[1]));
        f.points = Points { eyes: f.points.eyes.map(back), mouth: f.points.mouth.map(back) };
    }
    // The crop can show a second face, whose score may be the higher one.
    found.retain(|f| face.same(f));
    let score = top(&found);
    let Some(points) = blend(&found).filter(|_| score >= CLEAR_SCORE) else { return Ok(Err(UNCLEAR.into())) };
    // A turned face is found too, with wrong landmarks, but scores higher the right way up.
    let mut turned = points.tilt().abs() > MAX_TILT;
    for exif in [3, 6, 8] {
        turned = turned || top(&scan(&crop.clone().upright(exif), FACE_PX / size, model, names)?) > score - TURN_MARGIN;
    }
    Ok(if turned { Err("the face is not upright; turn the photo so that it is".into()) } else { Ok(points) })
}

fn top(faces: &[Face]) -> f64 {
    faces.iter().map(|f| f.score).fold(0.0, f64::max)
}

/// One detection per face; a small face in front of a large one is a face of its own.
fn distinct(mut found: Vec<Face>) -> Vec<Face> {
    found.sort_by(|a, b| b.score.total_cmp(&a.score));
    let mut kept: Vec<Face> = Vec::new();
    for f in found {
        let small_in_large = |k: &Face| k.area() < SMALLER * f.area();
        if kept.iter().all(|k| k.overlap(&f) < 0.4 || small_in_large(k)) {
            kept.push(f);
        }
    }
    kept.sort_by(|a, b| b.area().total_cmp(&a.area()));
    kept
}

fn load() -> TractResult<(Plan, Vec<String>)> {
    let model = tract_onnx::onnx().model_for_read(&mut Cursor::new(MODEL))?;
    let label = |o: &OutletId| model.outlet_label(*o).unwrap_or(&model.node(o.node).name).to_string();
    let names: Vec<String> = model.outputs.iter().map(label).collect();
    let shape = f32::fact([1, 3, CANVAS, CANVAS]);
    Ok((model.with_input_fact(0, shape.into())?.into_optimized()?.into_runnable()?, names))
}

/// The one face in the photo; two faces of similar size are refused, not guessed between.
pub fn face(m: &Img) -> Result<Points, String> {
    let broken = |e: TractError| format!("face detection failed: {e}");
    let (model, names) = load().map_err(broken)?;
    let mut found = Vec::new();
    for side in SIDES {
        found.extend(scan(m, side as f64 / m.w.max(m.h) as f64, &model, &names).map_err(broken)?);
    }
    match distinct(found).as_slice() {
        [] => Err("no face was found in the photo".into()),
        [a, b, ..] if b.area() > SMALLER * a.area() => {
            Err("the photo shows more than one face; crop it to one".into())
        }
        [a, ..] => refine(m, a, &model, &names).map_err(broken)?,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn at(x: f64, y: f64, side: f64, score: f64) -> Face {
        let p = (x, y);
        Face { score, rect: [x, y, side, side], points: Points { eyes: [p, p], mouth: [p, p] } }
    }

    #[test]
    #[ignore]
    fn measure_turns() {
        let (model, names) = load().unwrap();
        let mut files: Vec<_> = std::fs::read_dir(std::env::var("PHOTOS").unwrap()).unwrap().flatten().collect();
        files.sort_by_key(|f| f.path());
        for f in files {
            let Ok((m, _)) = img::decode(&std::fs::read(f.path()).unwrap()) else { continue };
            let mut line = f.file_name().to_string_lossy().into_owned();
            let mut found = Vec::new();
            for side in SIDES {
                found.extend(scan(&m, side as f64 / m.w.max(m.h) as f64, &model, &names).unwrap());
            }
            if let Some(f) = distinct(found).first() {
                let size = f.rect[2].max(f.rect[3]);
                let edge = |v: f64, n: usize| v.clamp(0.0, n as f64) as usize;
                let (cx, cy) = f.center();
                let c = m.crop(edge(cx - size, m.w), edge(cy - size, m.h), edge(cx + size, m.w), edge(cy + size, m.h));
                line += &format!("  {:.2}", f.score);
                for turn in [1, 3, 6, 8] {
                    line += &format!(" {:.2}", top(&scan(&c.clone().upright(turn), FACE_PX / size, &model, &names).unwrap()));
                }
            }
            println!("{line}  {:?}", face(&m).map(|p| (p.eyes[1].1 - p.eyes[0].1).atan2(p.eyes[1].0 - p.eyes[0].0).to_degrees() as i32));
        }
    }

    #[test]
    fn a_small_face_nearby_is_not_taken_for_the_large_one() {
        let main = at(100.0, 100.0, 200.0, 0.7);
        assert!(main.same(&at(110.0, 90.0, 180.0, 0.9)));
        assert!(!main.same(&at(320.0, 100.0, 90.0, 0.95)), "beside it");
        assert!(!main.same(&at(155.0, 155.0, 80.0, 0.95)), "in front of it");
        assert!(!main.same(&at(250.0, 100.0, 200.0, 0.95)), "as large, elsewhere");
    }

    #[test]
    fn a_small_face_with_a_higher_score_does_not_hide_the_large_one() {
        let faces = distinct(vec![at(100.0, 100.0, 200.0, 0.7), at(105.0, 98.0, 190.0, 0.8), at(150.0, 150.0, 80.0, 0.95)]);
        let sides: Vec<f64> = faces.iter().map(|f| f.rect[2]).collect();
        assert_eq!(sides, [190.0, 80.0]);
    }
}
