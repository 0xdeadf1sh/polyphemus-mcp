//! 8-bit RGB images and the OpenCV and Pillow resamplers the models were trained with.

use std::io::Cursor;

use image::ImageDecoder;

const MAX_PIXELS: usize = 120_000_000;

#[derive(Clone, Debug, PartialEq)]
pub struct Img {
    pub w: usize,
    pub h: usize,
    pub px: Vec<[u8; 3]>,
}

/// One output sample's first source index and its weights.
pub struct Taps(Vec<(isize, Vec<f64>)>);

fn sat(v: f64) -> u8 {
    (v + 0.5).floor().clamp(0.0, 255.0) as u8
}

impl Img {
    pub fn new(w: usize, h: usize) -> Self {
        Img { w, h, px: vec![[0; 3]; w * h] }
    }

    fn map(&self, f: impl Fn(usize, usize) -> (usize, usize)) -> Self {
        let mut out = Img::new(self.w, self.h);
        for y in 0..self.h {
            for x in 0..self.w {
                let (sx, sy) = f(x, y);
                out.px[y * self.w + x] = self.px[sy * self.w + sx];
            }
        }
        out
    }

    pub fn flip_h(&self) -> Self {
        self.map(|x, y| (self.w - 1 - x, y))
    }

    pub fn flip_v(&self) -> Self {
        self.map(|x, y| (x, self.h - 1 - y))
    }

    fn transpose(&self) -> Self {
        let mut out = Img::new(self.h, self.w);
        for y in 0..self.h {
            for x in 0..self.w {
                out.px[x * self.h + y] = self.px[y * self.w + x];
            }
        }
        out
    }

    pub fn crop(&self, x0: usize, y0: usize, x1: usize, y1: usize) -> Self {
        let mut out = Img::new(x1 - x0, y1 - y0);
        for y in y0..y1 {
            let row = &self.px[y * self.w + x0..y * self.w + x1];
            out.px[(y - y0) * (x1 - x0)..][..x1 - x0].copy_from_slice(row);
        }
        out
    }

    /// NCHW planes of `(v / 255 - 0.5) / 0.5`.
    pub fn chw(&self) -> Vec<f32> {
        (0..3).flat_map(|c| self.px.iter().map(move |p| (p[c] as f32 / 255.0 - 0.5) / 0.5)).collect()
    }

    /// Applies an EXIF orientation value; unknown values change nothing.
    pub fn upright(self, orientation: u32) -> Self {
        match orientation {
            2 => self.flip_h(),
            3 => self.flip_h().flip_v(),
            4 => self.flip_v(),
            5 => self.transpose(),
            6 => self.transpose().flip_h(),
            7 => self.transpose().flip_h().flip_v(),
            8 => self.transpose().flip_v(),
            _ => self,
        }
    }

    /// Encodes at quality 95 as `cv2.imwrite` does (4:2:0) and decodes again.
    pub fn jpeg_round_trip(&self) -> Result<Self, String> {
        let flat: Vec<u8> = self.px.iter().flatten().copied().collect();
        let view = turbojpeg::Image {
            pixels: flat.as_slice(),
            width: self.w,
            pitch: self.w * 3,
            height: self.h,
            format: turbojpeg::PixelFormat::RGB,
        };
        let bytes = turbojpeg::compress(view, 95, turbojpeg::Subsamp::Sub2x2).map_err(|e| e.to_string())?;
        jpeg(&bytes)
    }
}

fn jpeg(bytes: &[u8]) -> Result<Img, String> {
    let bad = |e: turbojpeg::Error| format!("cannot decode the JPEG: {e}");
    let head = turbojpeg::read_header(bytes).map_err(bad)?;
    if head.width * head.height > MAX_PIXELS {
        return Err("the photo is too large".into());
    }
    let d = turbojpeg::decompress(bytes, turbojpeg::PixelFormat::RGB).map_err(bad)?;
    let px = (0..d.height).flat_map(|y| d.pixels[y * d.pitch..][..d.width * 3].chunks_exact(3)).map(|p| [p[0], p[1], p[2]]);
    Ok(Img { w: d.width, h: d.height, px: px.collect() })
}

fn other(bytes: &[u8]) -> Result<Img, String> {
    let bad = |e: image::ImageError| format!("cannot decode the photo: {e}");
    let reader = image::ImageReader::new(Cursor::new(bytes)).with_guessed_format().map_err(|e| e.to_string())?;
    let d = reader.into_decoder().map_err(bad)?;
    let (w, h) = d.dimensions();
    if w as usize * h as usize > MAX_PIXELS {
        return Err("the photo is too large".into());
    }
    if !matches!(d.color_type(), image::ColorType::Rgb8 | image::ColorType::Rgba8 | image::ColorType::L8 | image::ColorType::La8) {
        return Err("only 8-bit photos are supported".into());
    }
    let rgba = image::DynamicImage::from_decoder(d).map_err(bad)?.into_rgba8();
    let over = |v: u8, a: u8| ((v as u32 * a as u32 + 127) / 255) as u8;
    let px = rgba.pixels().map(|p| [over(p[0], p[3]), over(p[1], p[3]), over(p[2], p[3])]).collect();
    Ok(Img { w: w as usize, h: h as usize, px })
}

/// A decoded, upright photo and its EXIF `DateTimeOriginal`.
pub fn decode(bytes: &[u8]) -> Result<(Img, Option<String>), String> {
    let img = if bytes.starts_with(&[0xFF, 0xD8]) { jpeg(bytes)? } else { other(bytes)? };
    let exif = exif::Reader::new().read_from_container(&mut Cursor::new(bytes)).ok();
    let field = |t| exif.as_ref().and_then(|e| e.get_field(t, exif::In::PRIMARY));
    let turn = field(exif::Tag::Orientation).and_then(|f| f.value.get_uint(0)).unwrap_or(1);
    let taken = field(exif::Tag::DateTimeOriginal).and_then(|f| match &f.value {
        exif::Value::Ascii(v) => v.first().map(|s| String::from_utf8_lossy(s).into_owned()),
        _ => None,
    });
    Ok((img.upright(turn), taken))
}

/// Keys cubic; OpenCV uses a = -0.75, Pillow a = -0.5.
fn cubic(x: f64, a: f64) -> f64 {
    let t = x.abs();
    if t <= 1.0 {
        ((a + 2.0) * t - (a + 3.0)) * t * t + 1.0
    } else if t < 2.0 {
        ((a * t - 5.0 * a) * t + 8.0 * a) * t - 4.0 * a
    } else {
        0.0
    }
}

pub fn linear_taps(from: usize, to: usize) -> Taps {
    let scale = from as f64 / to as f64;
    Taps((0..to).map(|d| {
        let f = (d as f64 + 0.5) * scale - 0.5;
        let s = f.floor();
        (s as isize, vec![1.0 - (f - s), f - s])
    }).collect())
}

/// cv2 `INTER_AREA` for a shrink.
fn area_taps(from: usize, to: usize) -> Taps {
    let scale = from as f64 / to as f64;
    Taps((0..to).map(|d| {
        let f1 = d as f64 * scale;
        let f2 = f1 + scale;
        let cell = scale.min(from as f64 - f1);
        let s1 = f1.ceil() as usize;
        let s2 = (f2.floor() as usize).min(from);
        let (mut start, mut w) = (s1, Vec::new());
        if s1 as f64 - f1 > 1e-3 {
            start = s1 - 1;
            w.push((s1 as f64 - f1) / cell);
        }
        w.extend((s1..s2).map(|_| 1.0 / cell));
        if f2 - s2 as f64 > 1e-3 && s2 < from {
            w.push((f2 - s2 as f64).min(1.0).min(cell) / cell);
        }
        (start as isize, w)
    }).collect())
}

fn cv_cubic_taps(from: usize, to: usize) -> Taps {
    let scale = from as f64 / to as f64;
    Taps((0..to).map(|d| {
        let f = (d as f64 + 0.5) * scale - 0.5;
        let s = f.floor();
        (s as isize - 1, (0..4).map(|i| cubic(f - s - (i as f64 - 1.0), -0.75)).collect())
    }).collect())
}

/// Pillow `BICUBIC`: the support widens on a shrink.
fn pil_bicubic_taps(from: usize, to: usize) -> Taps {
    let scale = from as f64 / to as f64;
    let fs = scale.max(1.0);
    Taps((0..to).map(|d| {
        let center = (d as f64 + 0.5) * scale;
        let lo = ((center - 2.0 * fs + 0.5) as isize).max(0) as usize;
        let hi = ((center + 2.0 * fs + 0.5) as usize).min(from);
        let mut w: Vec<f64> = (lo..hi).map(|i| cubic((i as f64 - center + 0.5) / fs, -0.5)).collect();
        let sum: f64 = w.iter().sum();
        w.iter_mut().for_each(|v| *v /= sum);
        (lo as isize, w)
    }).collect())
}

/// Horizontal pass first; Pillow rounds it to 8 bits, OpenCV does not.
fn resize(src: &Img, tx: &Taps, ty: &Taps, round: bool) -> Img {
    let (w, h) = (tx.0.len(), ty.0.len());
    let mut mid = vec![[0f64; 3]; w * src.h];
    let at = |i: isize, n: usize| i.clamp(0, n as isize - 1) as usize;
    for y in 0..src.h {
        let row = &src.px[y * src.w..][..src.w];
        for (x, (s, ws)) in tx.0.iter().enumerate() {
            let mut acc = [0f64; 3];
            for (k, wt) in ws.iter().enumerate() {
                let p = row[at(s + k as isize, src.w)];
                (0..3).for_each(|c| acc[c] += wt * p[c] as f64);
            }
            mid[y * w + x] = if round { acc.map(|v| sat(v) as f64) } else { acc };
        }
    }
    let mut out = Img::new(w, h);
    for (y, (s, ws)) in ty.0.iter().enumerate() {
        for x in 0..w {
            let mut acc = [0f64; 3];
            for (k, wt) in ws.iter().enumerate() {
                let p = mid[at(s + k as isize, src.h) * w + x];
                (0..3).for_each(|c| acc[c] += wt * p[c]);
            }
            out.px[y * w + x] = acc.map(sat);
        }
    }
    out
}

pub fn area(src: &Img, w: usize, h: usize) -> Img {
    resize(src, &area_taps(src.w, w), &area_taps(src.h, h), false)
}

pub fn linear(src: &Img, w: usize, h: usize) -> Img {
    resize(src, &linear_taps(src.w, w), &linear_taps(src.h, h), false)
}

pub fn cv_cubic(src: &Img, w: usize, h: usize) -> Img {
    resize(src, &cv_cubic_taps(src.w, w), &cv_cubic_taps(src.h, h), false)
}

pub fn pil_bicubic(src: &Img, w: usize, h: usize) -> Img {
    resize(src, &pil_bicubic_taps(src.w, w), &pil_bicubic_taps(src.h, h), true)
}

/// `cv2.warpPerspective` with a black border; `inv` maps crop pixels to source pixels.
pub fn warp(src: &Img, inv: &[f64; 9], s: usize, bicubic: bool) -> Img {
    let taps = if bicubic { -1..=2 } else { 0..=1 };
    let weight = |d: f64| if bicubic { cubic(d, -0.75) } else { 1.0 - d.abs() };
    let mut out = Img::new(s, s);
    for v in 0..s {
        for u in 0..s {
            let (a, b) = (u as f64, v as f64);
            let q = inv[6] * a + inv[7] * b + inv[8];
            let x = (inv[0] * a + inv[1] * b + inv[2]) / q;
            let y = (inv[3] * a + inv[4] * b + inv[5]) / q;
            let (x0, y0) = (x.floor(), y.floor());
            let mut acc = [0f64; 3];
            for j in taps.clone() {
                let sy = y0 as isize + j;
                if sy < 0 || sy >= src.h as isize {
                    continue;
                }
                let wy = weight(y - y0 - j as f64);
                for i in taps.clone() {
                    let sx = x0 as isize + i;
                    if sx < 0 || sx >= src.w as isize {
                        continue;
                    }
                    let w = wy * weight(x - x0 - i as f64);
                    let p = src.px[sy as usize * src.w + sx as usize];
                    (0..3).for_each(|c| acc[c] += w * p[c] as f64);
                }
            }
            out.px[v * s + u] = acc.map(sat);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ramp(w: usize, h: usize) -> Img {
        let mut m = Img::new(w, h);
        for (i, p) in m.px.iter_mut().enumerate() {
            *p = [(i * 7 % 256) as u8, (i * 13 % 256) as u8, (i * 29 % 256) as u8];
        }
        m
    }

    #[test]
    fn taps_sum_to_one_and_flat_images_stay_flat() {
        for (from, to) in [(5, 2), (448, 384), (100, 384), (1000, 512), (512, 224)] {
            for t in [linear_taps(from, to), cv_cubic_taps(from, to), pil_bicubic_taps(from, to)] {
                t.0.iter().for_each(|(_, w)| assert!((w.iter().sum::<f64>() - 1.0).abs() < 1e-12));
            }
        }
        assert_eq!(area_taps(5, 2).0[0].1.len(), 3);
        let flat = Img { w: 90, h: 70, px: vec![[77; 3]; 6300] };
        for out in [area(&flat, 33, 20), pil_bicubic(&flat, 200, 31), cv_cubic(&flat, 120, 90)] {
            assert!(out.px.iter().all(|p| *p == [77; 3]));
        }
    }

    #[test]
    fn exif_turns_match_their_definitions() {
        let m = ramp(3, 2);
        let six = m.clone().upright(6);
        assert_eq!((six.w, six.h), (2, 3));
        assert_eq!(six.px[1], m.px[0]);
        assert_eq!(m.clone().upright(8).px[2 * 2], m.px[0]);
        assert_eq!(m.clone().upright(3).px[5], m.px[0]);
        assert_eq!(m.clone().upright(1), m);
    }

    #[test]
    fn identity_warp_changes_nothing() {
        let m = ramp(16, 16);
        let id = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
        assert_eq!(warp(&m, &id, 16, true), m);
        assert_eq!(warp(&m, &id, 16, false), m);
    }

    #[test]
    fn what_is_not_a_photo_is_refused() {
        assert!(decode(b"").is_err());
        assert!(decode(b"%PDF-1.7 not a photo").is_err());
        assert!(decode(&[0xFF, 0xD8, 0xFF, 0x00]).is_err());
    }
}
