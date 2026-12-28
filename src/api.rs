//! The routes of the analysis server that a linked device uses.

use std::fs::File;
use std::path::Path;
use std::time::Duration;

use serde_json::{json, Value};
use ureq::{http::Response, Agent, Body};

const MAX_JSON: u64 = 4 << 20;
const MAX_FILE: u64 = 64 << 20;
/// Longest silence inside a transfer.
const STALL: Duration = Duration::from_secs(60);

pub struct Api {
    base: String,
    token: Option<String>,
    agent: Agent,
}

#[derive(Debug)]
pub struct Fail {
    pub code: String,
    pub text: String,
    pub retry_after: Option<u64>,
}

impl From<Fail> for String {
    fn from(f: Fail) -> String {
        match f.retry_after {
            Some(s) => format!("{} Try again in {s} s.", f.text),
            None => f.text,
        }
    }
}

type Reply<T> = Result<T, Fail>;

fn lost(e: impl std::fmt::Display) -> Fail {
    Fail { code: "offline".into(), text: format!("The server did not answer: {e}."), retry_after: None }
}

/// `https`, or plain `http` to this machine or where the user allowed it.
pub fn server_url(url: &str, insecure: bool) -> Result<String, String> {
    let url = url.trim().trim_end_matches('/');
    let u: ureq::http::Uri = url.parse().map_err(|_| "that is not a server address")?;
    let host = u.host().filter(|h| !h.is_empty()).ok_or("that is not a server address")?;
    if u.path().len() > 1 || u.query().is_some() || u.authority().is_some_and(|a| a.as_str().contains('@')) {
        return Err("give the server address without a path".into());
    }
    match u.scheme_str() {
        Some("https") => Ok(url.into()),
        Some("http") if insecure || matches!(host, "localhost" | "127.0.0.1" | "[::1]") => Ok(url.into()),
        Some("http") => Err("the address is not encrypted (http); add --insecure if the network itself is, as a VPN is".into()),
        _ => Err("the address must start with https://".into()),
    }
}

impl Api {
    pub fn new(base: &str, token: Option<&str>) -> Self {
        let agent = Agent::config_builder()
            .http_status_as_error(false)
            .max_redirects(0)
            .timeout_connect(Some(Duration::from_secs(15)))
            .timeout_recv_response(Some(Duration::from_secs(300)))
            .timeout_per_read(Some(STALL))
            .timeout_per_write(Some(STALL))
            .user_agent("polyphemus-mcp")
            .build()
            .new_agent();
        Api { base: base.into(), token: token.map(String::from), agent }
    }

    fn url(&self, path: &str) -> String {
        format!("{}{path}", self.base)
    }

    fn bearer(&self) -> String {
        format!("Bearer {}", self.token.as_deref().unwrap_or_default())
    }

    fn checked(r: Result<Response<Body>, ureq::Error>) -> Reply<Response<Body>> {
        let mut r = r.map_err(lost)?;
        if r.status().is_success() {
            return Ok(r);
        }
        let retry_after = r.headers().get("retry-after").and_then(|v| v.to_str().ok()?.parse().ok());
        let status = r.status().as_u16();
        let v: Value = r.body_mut().with_config().limit(MAX_JSON).read_json().unwrap_or_default();
        let text = v["message"].as_str().map_or_else(|| format!("The server answered {status}."), String::from);
        Err(Fail { code: v["error"].as_str().unwrap_or("http").into(), text, retry_after })
    }

    fn body(r: Reply<Response<Body>>) -> Reply<Value> {
        r?.body_mut().with_config().limit(MAX_JSON).read_json().map_err(lost)
    }

    pub fn get(&self, path: &str) -> Reply<Value> {
        let r = self.agent.get(self.url(path)).header("authorization", self.bearer()).call();
        Self::body(Self::checked(r))
    }

    pub fn bytes(&self, path: &str) -> Reply<Vec<u8>> {
        let r = self.agent.get(self.url(path)).header("authorization", self.bearer()).call();
        Self::checked(r)?.body_mut().with_config().limit(MAX_FILE).read_to_vec().map_err(lost)
    }

    pub fn delete(&self, path: &str) -> Reply<()> {
        Self::checked(self.agent.delete(self.url(path)).header("authorization", self.bearer()).call()).map(drop)
    }

    pub fn redeem(&self, code: &str, name: &str, token: &str) -> Reply<Value> {
        let r = self.agent.post(self.url("/v1/redeem")).send_json(json!({"code": code, "name": name, "token": token}));
        Self::body(Self::checked(r))
    }

    pub fn put_file(&self, path: &str, file: &Path) -> Reply<()> {
        let f = File::open(file).map_err(lost)?;
        let len = f.metadata().map_err(lost)?.len();
        let r = self.agent.put(self.url(path)).header("authorization", self.bearer());
        let r = r.header("content-type", "application/octet-stream").header("content-length", len.to_string());
        Self::checked(r.send(f)).map(drop)
    }

    pub fn post(&self, path: &str, body: &[u8]) -> Reply<Value> {
        let r = self.agent.post(self.url(path)).header("authorization", self.bearer());
        Self::body(Self::checked(r.header("content-type", "application/octet-stream").send(body)))
    }

    /// One tool of the server's own MCP route, which needs no token.
    pub fn tool(&self, name: &str, args: Value) -> Reply<Value> {
        let msg = json!({"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": name, "arguments": args}});
        let r = self.agent.post(self.url("/mcp")).header("accept", "application/json, text/event-stream");
        let mut v = Self::body(Self::checked(r.send_json(msg)))?;
        if v["error"].is_object() || v["result"]["isError"] == true {
            return Err(Fail { code: "mcp".into(), text: "The server refused the question.".into(), retry_after: None });
        }
        Ok(v["result"]["structuredContent"].take())
    }
}

#[cfg(test)]
mod tests {
    use super::server_url;

    #[test]
    fn plain_http_needs_this_machine_or_consent() {
        assert_eq!(server_url("https://a.example/", false).unwrap(), "https://a.example");
        assert!(server_url("http://127.0.0.1:7800", false).is_ok());
        assert!(server_url("http://a.example", false).is_err());
        assert!(server_url("http://a.example", true).is_ok());
        for bad in ["", "a.example", "ftp://a", "https://", "https://a/b", "https://u:p@a", "http://localhost.evil.example"] {
            assert!(server_url(bad, false).is_err(), "{bad}");
        }
    }
}
