//! Face crop, input vector and output decoding.

use serde_json::{json, Value};

use crate::detect::Points;
use crate::img::{self, Img};
use crate::pack::{self, sigmoid};

pub const SIDE: usize = 224;
const FIRST_YEAR: i32 = 1826;

type P = (f64, f64);

/// Fractional capture year; `None` when unknown.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Taken(pub Option<f64>);

fn days_in(y: i32, m: u32) -> u32 {
    match m {
        2 if y % 4 == 0 && (y % 100 != 0 || y % 400 == 0) => 29,
        2 => 28,
        4 | 6 | 9 | 11 => 30,
        _ => 31,
    }
}

fn fraction(y: i32, m: Option<u32>, d: Option<u32>) -> f64 {
    y as f64 + match (m, d) {
        (Some(m), Some(d)) => (m - 1) as f64 / 12.0 + (d - 1) as f64 / 365.25,
        (Some(m), None) => (m as f64 - 0.5) / 12.0,
        _ => 0.5,
    }
}

impl Taken {
    /// `YYYY`, `YYYY-MM` or `YYYY-MM-DD`, not after `today`.
    pub fn parse(s: &str, today: (i32, u32, u32)) -> Result<Self, String> {
        let bad = || "taken must be YYYY, YYYY-MM or YYYY-MM-DD, and not in the future".to_string();
        let parts: Vec<&str> = s.trim().split('-').collect();
        if parts[0].len() != 4 || parts.len() > 3 || parts[1..].iter().any(|p| p.len() != 2) {
            return Err(bad());
        }
        let n: Vec<u32> = parts.iter().map(|p| p.parse()).collect::<Result<_, _>>().map_err(|_| bad())?;
        let (y, m, d) = (n[0] as i32, n.get(1).copied(), n.get(2).copied());
        let ok = y >= FIRST_YEAR
            && m.is_none_or(|m| (1..=12).contains(&m))
            && d.is_none_or(|d| d >= 1 && d <= days_in(y, m.unwrap_or(1)))
            && (y, m.unwrap_or(1), d.unwrap_or(1)) <= today;
        if ok { Ok(Taken(Some(fraction(y, m, d)))) } else { Err(bad()) }
    }

    /// EXIF `DateTimeOriginal`; unknown when malformed, in the future or a camera's clock default.
    pub fn from_exif(s: Option<&str>, today: (i32, u32, u32)) -> Self {
        let Some((date, time)) = s.and_then(|s| s.trim().split_once(' ')) else { return Taken(None) };
        let default = date.ends_with(":01:01") && time == "00:00:00";
        if default && ["1970", "1980", "2000", "2001", "2002"].iter().any(|y| date.starts_with(y)) {
            return Taken(None);
        }
        if date.split(':').count() != 3 {
            return Taken(None);
        }
        Taken::parse(&date.replace(':', "-"), today).unwrap_or_default()
    }
}

/// Gauss-Jordan for the map taking `src` corners to `dst` corners, h22 = 1.
fn homography(src: [P; 4], dst: [P; 4]) -> Result<[f64; 9], String> {
    let mut a = [[0f64; 9]; 8];
    for i in 0..4 {
        let ((x, y), (u, v)) = (src[i], dst[i]);
        a[2 * i] = [x, y, 1.0, 0.0, 0.0, 0.0, -u * x, -u * y, u];
        a[2 * i + 1] = [0.0, 0.0, 0.0, x, y, 1.0, -v * x, -v * y, v];
    }
    for c in 0..8 {
        let p = (c..8).max_by(|i, j| a[*i][c].abs().total_cmp(&a[*j][c].abs())).unwrap();
        if a[p][c].abs() < 1e-12 {
            return Err("the face landmarks are degenerate".into());
        }
        a.swap(c, p);
        let row = a[c];
        for (r, line) in a.iter_mut().enumerate() {
            if r != c {
                let f = line[c] / row[c];
                (c..9).for_each(|k| line[k] -= f * row[k]);
            }
        }
    }
    let mut h = [1.0; 9];
    (0..8).for_each(|i| h[i] = a[i][8] / a[i][i]);
    Ok(h)
}

/// The aligned square around the face, after one JPEG pass, as the training photos were prepared.
pub fn crop(m: &Img, p: &Points) -> Result<Img, String> {
    let add = |a: P, b: P, s: f64| (a.0 + b.0 * s, a.1 + b.1 * s);
    let mid = |a: P, b: P| ((a.0 + b.0) / 2.0, (a.1 + b.1) / 2.0);
    let eyes = mid(p.eyes[0], p.eyes[1]);
    let e2e = add(p.eyes[1], p.eyes[0], -1.0);
    let e2m = add(mid(p.mouth[0], p.mouth[1]), eyes, -1.0);
    let x = (e2e.0 + e2m.1, e2e.1 - e2m.0);
    let n = x.0.hypot(x.1);
    if n.is_nan() || n < 1e-9 {
        return Err("the face landmarks are degenerate".into());
    }
    let len = (2.0 * e2e.0.hypot(e2e.1)).max(1.8 * e2m.0.hypot(e2m.1));
    let x = (x.0 / n * len, x.1 / n * len);
    let y = (-x.1, x.0);
    let c = add(eyes, e2m, 0.1);
    let quad = [(-1.0, -1.0), (-1.0, 1.0), (1.0, 1.0), (1.0, -1.0)].map(|(i, j)| add(add(c, x, i), y, j));
    let side = 2.0 * len;
    if side < 24.0 {
        return Err("the face is too small in the photo".into());
    }
    let s = (side.round_ties_even() as usize).clamp(16, 512);
    let f = s as f64;
    let inv = homography([(0.0, 0.0), (0.0, f), (f, f), (f, 0.0)], quad)?;
    let c = img::warp(m, &inv, s, side <= f).jpeg_round_trip()?;
    Ok(if s > SIDE { img::area(&c, SIDE, SIDE) } else { img::cv_cubic(&c, SIDE, SIDE) })
}

/// Refuses a pack whose slots are not the ones `input` writes.
pub fn check(meta: &Value) -> Result<(), String> {
    let (k, cov, year) = (pack::int(meta, "d_embed")?, pack::int(meta, "d_cov")?, pack::int(meta, "year_slot")?);
    let hinge = pack::int(meta, "year_hinge_slot")?;
    let groups = meta["groups"].as_array().map_or(0, Vec::len);
    let ages = pack::floats(meta, "age_knots")?.len();
    let years = pack::floats(meta, "year_knots")?.len();
    let ok = meta["contract"] == "face-v2.1"
        && year == k + 4
        && hinge == k + 5 + 2 * groups + ages
        && hinge + years == k + cov
        && k + cov <= pack::int(meta, "D")?;
    if ok { Ok(()) } else { Err("the face model has a layout this version does not know".into()) }
}

/// Embedding and covariates; no condition is ever revealed.
pub fn input(meta: &Value, z: &[f32], age: Option<f64>, female: Option<bool>, taken: Taken) -> Result<Vec<f64>, String> {
    let k = pack::int(meta, "d_embed")?;
    if z.len() != k {
        return Err("the embedding has the wrong size".into());
    }
    let mut x: Vec<f64> = z.iter().map(|v| *v as f64).collect();
    x.resize(pack::int(meta, "D")?, 0.0);
    let max = meta["year_max"].as_f64().ok_or("heads_packed.json has no year_max")?;
    let year = taken.0.unwrap_or(max).min(max);
    x[k + 4] = (year - 2000.0) / 50.0;
    if let Some(f) = female {
        x[k + 2] = f64::from(f);
        x[k + 3] = 1.0;
    }
    let hinge = pack::int(meta, "year_hinge_slot")?;
    let ages = pack::floats(meta, "age_knots")?;
    if let Some(a) = age {
        x[k] = a / 100.0;
        x[k + 1] = 1.0;
        for (i, v) in ages.iter().enumerate() {
            x[hinge - ages.len() + i] = (a - v).max(0.0) / 50.0;
        }
    }
    for (i, v) in pack::floats(meta, "year_knots")?.iter().enumerate() {
        x[hinge + i] = (year - v).max(0.0) / 50.0;
    }
    Ok(x)
}

/// Risk of death within `t` years, with the model pack's calibration.
fn survival(meta: &Value, y: &[f64], age: Option<f64>, t: f64) -> Result<f64, String> {
    let from = meta["layout"]["surv"]["out"][0].as_u64().ok_or("heads_packed.json has no surv range")? as usize;
    let p = pack::floats(&meta["calibration"], "params")?;
    if meta["gate"] != "passed" || p.len() != 5 {
        return Err("the survival output is not calibrated".into());
    }
    let f = age.map_or([0.0; 3], |a| [40.0 - a, a - 60.0, a - 75.0].map(|v: f64| v.max(0.0) / 10.0));
    let shift = p[1] + p[2] * f[0] + p[3] * f[1] + p[4] * f[2];
    let edges = pack::floats(meta, "surv_edges")?;
    let alive: f64 = (0..6).filter(|k| edges[k + 1] <= t).map(|k| sigmoid(-(p[0] * y[from + k] + shift))).product();
    Ok(1.0 - alive)
}

fn round(v: f64, places: i32) -> f64 {
    let s = 10f64.powi(places);
    (v * s).round() / s
}

/// Outputs by the name the server's `model_details` gives them.
pub fn decode(meta: &Value, y: &[f64], age: Option<f64>, taken: Taken) -> Result<Vec<(&'static str, Value)>, String> {
    let years = y[0] * 20.0 + 40.0;
    let spread = (y[1] + 4.0).exp().sqrt();
    let mu = y[10] + 3.2;
    let sd = (y[11].exp() * 0.04 + 0.001).sqrt();
    if !(spread.is_finite() && sd.is_finite() && (-20.0..130.0).contains(&years)) {
        return Err("the result is out of range".into());
    }
    // The model's output is a line without a floor, so an infant can come out just below zero.
    let (years, youngest) = (years.max(0.0), (years - spread).max(0.0));
    let cutoff = meta["claims"][0]["capture_year_max"].as_f64().unwrap_or(f64::NEG_INFINITY);
    let reading = match taken.0 {
        Some(t) if t <= cutoff && age.is_none_or(|a| a >= 40.0) => "probability, for the public figures it was tested on",
        Some(t) if t <= cutoff => "ranks people against each other; not a probability",
        _ => "ranks people against each other; not a probability for the years after this photo",
    };
    Ok(vec![
        ("age", json!({"years": round(years, 1), "one_sd_range": [round(youngest, 1), round(years + spread, 1)]})),
        ("sex", json!({"probability_female": round(sigmoid(y[2]), 3)})),
        ("bmi", json!({"value": round(mu.exp(), 1), "one_sd_range": [round((mu - sd).exp(), 1), round((mu + sd).exp(), 1)]})),
        ("survival", json!({"death_within_10_years": round(survival(meta, y, age, 10.0)?, 3), "reading": reading})),
    ])
}

#[cfg(test)]
mod tests {
    use super::*;

    const TODAY: (i32, u32, u32) = (2026, 12, 28);

    #[test]
    fn dates_become_years_and_the_rest_is_refused() {
        let year = |s| Taken::parse(s, TODAY).unwrap().0.unwrap();
        assert_eq!(year("1995"), 1995.5);
        assert!((year("1995-03") - (1995.0 + 2.5 / 12.0)).abs() < 1e-12);
        assert!((year("1995-03-11") - (1995.0 + 2.0 / 12.0 + 10.0 / 365.25)).abs() < 1e-12);
        for bad in ["", "95", "2027", "2026-12-29", "2025-02-29", "1995-13", "1995-3", "1700", "1995-03-11-1", "-995"] {
            assert!(Taken::parse(bad, TODAY).is_err(), "{bad}");
        }
        assert_eq!(Taken::from_exif(Some("2000:01:01 00:00:00"), TODAY), Taken(None));
        assert_eq!(Taken::from_exif(Some("0000:00:00 00:00:00"), TODAY), Taken(None));
        assert_eq!(Taken::from_exif(Some("2010"), TODAY), Taken(None));
        assert!(Taken::from_exif(Some("2010:05:06 07:08:09"), TODAY).0.is_some());
    }

    #[test]
    fn an_age_just_below_zero_is_zero() {
        let meta = json!({
            "layout": {"surv": {"out": [3, 9]}}, "gate": "passed", "calibration": {"params": [1.0, 0.0, 0.0, 0.0, 0.0]},
            "surv_edges": [0.0, 1.0, 2.0, 5.0, 10.0, 15.0, 20.0], "claims": [{"capture_year_max": 2004.0}],
        });
        let age = |years: f64| {
            let mut y = vec![0.0; 12];
            y[0] = (years - 40.0) / 20.0;
            decode(&meta, &y, None, Taken(None)).map(|out| out[0].1.clone())
        };
        let infant = age(-0.4).unwrap();
        assert_eq!((&infant["years"], &infant["one_sd_range"][0]), (&json!(0.0), &json!(0.0)));
        assert_eq!(age(34.0).unwrap()["years"], 34.0);
        assert!(age(-30.0).is_err());
    }

    #[test]
    fn homography_takes_corners_to_corners() {
        let dst = [(10.0, 20.0), (5.0, 90.0), (80.0, 95.0), (85.0, 12.0)];
        let src = [(0.0, 0.0), (0.0, 64.0), (64.0, 64.0), (64.0, 0.0)];
        let h = homography(src, dst).unwrap();
        for ((x, y), (u, v)) in src.into_iter().zip(dst) {
            let w = h[6] * x + h[7] * y + h[8];
            assert!(((h[0] * x + h[1] * y + h[2]) / w - u).abs() < 1e-9);
            assert!(((h[3] * x + h[4] * y + h[5]) / w - v).abs() < 1e-9);
        }
        assert!(homography(src, [(1.0, 1.0); 4]).is_err());
    }
}
