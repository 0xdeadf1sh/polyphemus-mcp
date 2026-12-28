//! The paired phone: one TLS connection per question, to a key pinned when the phone was paired.

use std::io::{Read, Write};
use std::net::{TcpStream, ToSocketAddrs};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use hmac::{Hmac, Mac};
use rustls::client::danger::{HandshakeSignatureValid, ServerCertVerified, ServerCertVerifier};
use rustls::crypto::{aws_lc_rs, verify_tls13_signature, CryptoProvider};
use rustls::pki_types::{CertificateDer, ServerName, UnixTime};
use rustls::{CertificateError, ClientConfig, ClientConnection, DigitallySignedStruct, Error, SignatureScheme, StreamOwned};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};

use crate::store::Store;

pub const PORT: u16 = 47_811;
const MAX_REPLY: usize = 16 << 20;
const CODE_LEN: usize = 20;
const OURS: &str = "polyphemus pair v1 computer";
const THEIRS: &str = "polyphemus pair v1 phone";

type Pin = [u8; 32];

#[derive(Debug)]
struct Pinned {
    want: Option<Pin>,
    seen: Mutex<Option<Pin>>,
    provider: Arc<CryptoProvider>,
}

impl ServerCertVerifier for Pinned {
    fn verify_server_cert(
        &self,
        cert: &CertificateDer<'_>,
        _chain: &[CertificateDer<'_>],
        _name: &ServerName<'_>,
        _ocsp: &[u8],
        _now: UnixTime,
    ) -> Result<ServerCertVerified, Error> {
        let got: Pin = Sha256::digest(cert).into();
        if self.want.is_some_and(|w| w != got) {
            return Err(Error::InvalidCertificate(CertificateError::ApplicationVerificationFailure));
        }
        *self.seen.lock().unwrap() = Some(got);
        Ok(ServerCertVerified::assertion())
    }

    fn verify_tls12_signature(
        &self,
        _message: &[u8],
        _cert: &CertificateDer<'_>,
        _dss: &DigitallySignedStruct,
    ) -> Result<HandshakeSignatureValid, Error> {
        Err(Error::General("TLS 1.3 only".into()))
    }

    fn verify_tls13_signature(
        &self,
        message: &[u8],
        cert: &CertificateDer<'_>,
        dss: &DigitallySignedStruct,
    ) -> Result<HandshakeSignatureValid, Error> {
        verify_tls13_signature(message, cert, dss, &self.provider.signature_verification_algorithms)
    }

    fn supported_verify_schemes(&self) -> Vec<SignatureScheme> {
        self.provider.signature_verification_algorithms.supported_schemes()
    }
}

struct Line {
    tls: StreamOwned<ClientConnection, TcpStream>,
    pin: Pin,
}

impl Line {
    fn open(address: &str, want: Option<Pin>) -> Result<Self, String> {
        let gone = |_| {
            format!(
                "The phone did not answer at {address}. It has to be on the same Wi-Fi, with computer access switched on \
                 in the Polyphemus app. If its address there has changed, the user runs: polyphemus-mcp phone address <address>"
            )
        };
        let to = address.to_socket_addrs().ok().and_then(|mut a| a.next()).ok_or("that is not an address")?;
        let mut tcp = TcpStream::connect_timeout(&to, Duration::from_secs(5)).map_err(gone)?;
        let limit = |s: &TcpStream, d| s.set_read_timeout(Some(d)).and_then(|()| s.set_write_timeout(Some(d)));
        limit(&tcp, Duration::from_secs(10)).map_err(gone)?;

        let provider = Arc::new(aws_lc_rs::default_provider());
        let pinned = Arc::new(Pinned { want, seen: Mutex::new(None), provider: provider.clone() });
        let mut config = ClientConfig::builder_with_provider(provider)
            .with_protocol_versions(&[&rustls::version::TLS13])
            .map_err(|e| e.to_string())?
            .dangerous()
            .with_custom_certificate_verifier(pinned.clone())
            .with_no_client_auth();
        config.enable_sni = false;
        let name = ServerName::try_from("phone").map_err(|e| e.to_string())?;
        let mut tls = ClientConnection::new(Arc::new(config), name).map_err(|e| e.to_string())?;
        while tls.is_handshaking() {
            if let Err(e) = tls.complete_io(&mut tcp) {
                let other = matches!(
                    e.get_ref().and_then(|e| e.downcast_ref::<Error>()),
                    Some(Error::InvalidCertificate(_))
                );
                return Err(if other {
                    "What answered is not the paired phone, so nothing was sent. If the app was set up again, the user pairs it again.".into()
                } else {
                    gone(e)
                });
            }
        }
        limit(&tcp, Duration::from_secs(60)).map_err(gone)?;
        let pin = pinned.seen.lock().unwrap().ok_or("the phone showed no key")?;
        Ok(Line { tls: StreamOwned::new(tls, tcp), pin })
    }

    /// One frame each way: four bytes of length, then JSON.
    fn ask(&mut self, v: &Value) -> Result<Value, String> {
        let body = v.to_string();
        let len = u32::try_from(body.len()).map_err(|_| "the question is too long")?;
        let run = |s: &mut dyn ReadWrite| -> std::io::Result<Option<Vec<u8>>> {
            s.write_all(&len.to_be_bytes())?;
            s.write_all(body.as_bytes())?;
            s.flush()?;
            let mut n = [0u8; 4];
            s.read_exact(&mut n)?;
            let n = u32::from_be_bytes(n) as usize;
            if n > MAX_REPLY {
                return Ok(None);
            }
            let mut out = vec![0u8; n];
            s.read_exact(&mut out)?;
            Ok(Some(out))
        };
        let out = run(&mut self.tls).map_err(|_| "The phone stopped answering.")?;
        out.and_then(|b| serde_json::from_slice(&b).ok()).ok_or_else(|| "The phone's answer could not be read.".into())
    }
}

trait ReadWrite: Read + Write {}
impl<T: Read + Write> ReadWrite for T {}

/// Upper case, without separators; the letters that look like digits become those digits.
fn code(typed: &str) -> Option<String> {
    let c: String = typed
        .chars()
        .filter(|c| !c.is_whitespace() && *c != '-')
        .map(|c| match c.to_ascii_uppercase() {
            'O' => '0',
            'I' | 'L' => '1',
            c => c,
        })
        .collect();
    (c.len() == CODE_LEN && c.bytes().all(|b| b"0123456789ABCDEFGHJKMNPQRSTVWXYZ".contains(&b))).then_some(c)
}

fn proof(code: &str, who: &str, pin: &Pin) -> Hmac<Sha256> {
    let mut m = <Hmac<Sha256> as Mac>::new_from_slice(code.as_bytes()).expect("any length is a key");
    m.update(who.as_bytes());
    m.update(pin);
    m
}

fn full(address: &str) -> Result<String, String> {
    let a = address.trim();
    if a.is_empty() || a.contains(['/', '@', ' ']) {
        return Err("give the address the app shows, such as 192.0.2.5".into());
    }
    Ok(if a.contains(':') { a.into() } else { format!("{a}:{PORT}") })
}

fn refused(v: &Value) -> String {
    v["text"].as_str().unwrap_or("The phone refused.").into()
}

pub fn paired(store: &Store) -> Result<bool, String> {
    Ok(store.config()?["phone"].is_object())
}

pub fn pair(store: &Store, address: &str, typed: &str, name: &str) -> Result<(), String> {
    if paired(store)? {
        return Err("a phone is already paired; run polyphemus-mcp phone unpair first".into());
    }
    let address = full(address)?;
    let code = code(typed).ok_or("that is not a pairing code; it has 20 letters and digits")?;
    let mut line = Line::open(&address, None)?;
    let mine = hex::encode(proof(&code, OURS, &line.pin).finalize().into_bytes());
    let r = line.ask(&json!({"op": "pair", "name": name, "proof": mine}))?;
    if r["ok"] != true {
        return Err(refused(&r));
    }
    let theirs = r["proof"].as_str().and_then(|p| hex::decode(p).ok()).unwrap_or_default();
    proof(&code, THEIRS, &line.pin).verify_slice(&theirs).map_err(|_| "What answered is not the phone that shows this code.")?;
    let token = r["token"].as_str().ok_or("the phone gave no token")?;
    store.edit_config(|c| {
        c["phone"] = json!({"address": address, "pin": hex::encode(line.pin), "token": token});
        Ok(())
    })
}

pub fn ask(store: &Store, mut v: Value) -> Result<Value, String> {
    let config = store.config()?;
    let p = &config["phone"];
    let (Some(address), Some(token)) = (p["address"].as_str(), p["token"].as_str()) else {
        return Err("No phone is paired. The user opens Settings, Agent, Computers in the Polyphemus app, taps Pair, \
                    then runs: polyphemus-mcp phone pair <address> <code>"
            .into());
    };
    let pin = p["pin"].as_str().and_then(|h| hex::decode(h).ok()).and_then(|b| Pin::try_from(b).ok());
    let mut line = Line::open(address, Some(pin.ok_or("the pairing is damaged; pair the phone again")?))?;
    v["token"] = token.into();
    let r = line.ask(&v)?;
    if r["ok"] == true { Ok(r) } else { Err(refused(&r)) }
}

pub fn set_address(store: &Store, address: &str) -> Result<(), String> {
    store.edit_config(|c| {
        if !c["phone"].is_object() {
            return Err("no phone is paired".into());
        }
        c["phone"]["address"] = full(address)?.into();
        Ok(())
    })
}

/// Forgets the phone here in any case; an error says that the phone may still list this computer.
pub fn unpair(store: &Store) -> Result<(), String> {
    if !paired(store)? {
        return Err("no phone is paired".into());
    }
    let told = ask(store, json!({"op": "forget"}));
    store.edit_config(|c| {
        c.as_object_mut().map(|o| o.remove("phone"));
        Ok(())
    })?;
    told.map(drop).map_err(|e| format!("Unpaired here. If the phone still lists this computer, remove it there. {e}"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use rustls::pki_types::PrivatePkcs8KeyDer;
    use rustls::{ServerConfig, ServerConnection};
    use std::net::TcpListener;

    const CODE: &str = "ABCDEFGHJKMNPQRSTVWX";

    struct Fake {
        address: String,
        config: Arc<ServerConfig>,
        pin: Pin,
        listener: TcpListener,
    }

    fn fake() -> Fake {
        let c = rcgen::generate_simple_self_signed(vec!["phone".into()]).unwrap();
        let der = c.cert.der().clone();
        let pin = Sha256::digest(&der).into();
        let key = PrivatePkcs8KeyDer::from(c.signing_key.serialize_der());
        let config = ServerConfig::builder_with_provider(Arc::new(aws_lc_rs::default_provider()))
            .with_protocol_versions(&[&rustls::version::TLS13])
            .unwrap()
            .with_no_client_auth()
            .with_single_cert(vec![der], key.into())
            .unwrap();
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        Fake { address: listener.local_addr().unwrap().to_string(), config: Arc::new(config), pin, listener }
    }

    /// Answers one connection; `None` when the handshake or the question never came.
    fn serve(f: Fake, answer: impl FnOnce(&Value, &Pin) -> Value + Send + 'static) -> std::thread::JoinHandle<Option<Value>> {
        std::thread::spawn(move || {
            let (tcp, _) = f.listener.accept().unwrap();
            let mut s = StreamOwned::new(ServerConnection::new(f.config).unwrap(), tcp);
            let mut n = [0u8; 4];
            s.read_exact(&mut n).ok()?;
            let mut b = vec![0u8; u32::from_be_bytes(n) as usize];
            s.read_exact(&mut b).ok()?;
            let v: Value = serde_json::from_slice(&b).unwrap();
            let r = answer(&v, &f.pin).to_string();
            s.write_all(&(r.len() as u32).to_be_bytes()).unwrap();
            s.write_all(r.as_bytes()).unwrap();
            s.flush().unwrap();
            Some(v)
        })
    }

    fn store() -> (tempfile::TempDir, Store) {
        let t = tempfile::tempdir().unwrap();
        let s = Store::at(t.path().join("h")).unwrap();
        (t, s)
    }

    fn grant(with: &'static str) -> impl FnOnce(&Value, &Pin) -> Value {
        move |v, pin| {
            let theirs = hex::decode(v["proof"].as_str().unwrap()).unwrap();
            assert!(proof(CODE, OURS, pin).verify_slice(&theirs).is_ok());
            json!({"ok": true, "token": "t", "proof": hex::encode(proof(with, THEIRS, pin).finalize().into_bytes())})
        }
    }

    #[test]
    fn a_code_is_read_as_people_type_it() {
        assert_eq!(code("abcde-fghjk-mnpqr-stvwx").as_deref(), Some(CODE));
        assert_eq!(code("OIL00 00000 00000 00000").as_deref(), Some("01100000000000000000"));
        for bad in ["", "ABCDE", "ABCDE-FGHJK-MNPQR-STVWU", "ABCDE-FGHJK-MNPQR-STVWXY"] {
            assert!(code(bad).is_none(), "{bad}");
        }
    }

    #[test]
    fn a_phone_pairs_answers_and_is_forgotten() {
        let (_t, s) = store();
        let f = fake();
        let address = f.address.clone();
        let h = serve(f, grant(CODE));
        pair(&s, &address, "abcde-fghjk-mnpqr-stvwx", "laptop").unwrap();
        assert_eq!(h.join().unwrap().unwrap()["name"], "laptop");
        assert!(paired(&s).unwrap());
        assert!(pair(&s, &address, CODE, "laptop").is_err());
        assert!(unpair(&s).unwrap_err().contains("still lists"));
        assert!(!paired(&s).unwrap());
    }

    #[test]
    fn a_phone_that_does_not_know_the_code_is_not_paired() {
        let (_t, s) = store();
        let f = fake();
        let address = f.address.clone();
        let h = serve(f, grant("00000000000000000000"));
        assert!(pair(&s, &address, CODE, "laptop").is_err());
        h.join().unwrap();
        assert!(!paired(&s).unwrap());
    }

    #[test]
    fn the_token_goes_only_to_the_pinned_key() {
        let (_t, s) = store();
        let (right, wrong) = (fake(), fake());
        let set = |address: &str, pin: Pin| {
            let phone = json!({"address": address, "pin": hex::encode(pin), "token": "secret"});
            s.edit_config(|c| { c["phone"] = phone; Ok(()) }).unwrap()
        };
        set(&wrong.address, right.pin);
        let h = serve(wrong, |_, _| json!({"ok": true}));
        assert!(ask(&s, json!({"op": "tables"})).unwrap_err().contains("not the paired phone"));
        assert!(h.join().unwrap().is_none(), "nothing was sent");
        set(&right.address, right.pin);
        let h = serve(right, |_, _| json!({"ok": true, "text": "bg(ts, mgdl)"}));
        assert_eq!(ask(&s, json!({"op": "tables"})).unwrap()["text"], "bg(ts, mgdl)");
        assert_eq!(h.join().unwrap().unwrap()["token"], "secret");
    }
}
