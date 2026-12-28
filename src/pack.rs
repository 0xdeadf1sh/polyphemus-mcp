//! Small helpers over a model's `heads_packed.json`.

use serde_json::Value;
use sha2::{Digest, Sha256};

pub fn sigmoid(v: f64) -> f64 {
    if v >= 0.0 { 1.0 / (1.0 + (-v).exp()) } else { v.exp() / (1.0 + v.exp()) }
}

pub fn softmax(v: &[f64]) -> Vec<f64> {
    let m = v.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let e: Vec<f64> = v.iter().map(|x| (x - m).exp()).collect();
    let s: f64 = e.iter().sum();
    e.into_iter().map(|x| x / s).collect()
}

pub fn int(v: &Value, k: &str) -> Result<usize, String> {
    v[k].as_u64().map(|n| n as usize).ok_or_else(|| format!("heads_packed.json has no {k}"))
}

pub fn strings(v: &Value) -> Option<Vec<&str>> {
    v.as_array()?.iter().map(Value::as_str).collect()
}

pub fn floats(v: &Value, k: &str) -> Result<Vec<f64>, String> {
    let list = v[k].as_array().and_then(|a| a.iter().map(Value::as_f64).collect());
    list.ok_or_else(|| format!("heads_packed.json has no {k}"))
}

pub fn sha256(bytes: &[u8]) -> String {
    hex::encode(Sha256::digest(bytes))
}
