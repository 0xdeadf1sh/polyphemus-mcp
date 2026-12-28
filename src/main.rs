//! `polyphemus-mcp`: see `README.md`.

mod api;
#[cfg(test)]
mod check;
mod detect;
mod face;
mod img;
mod mcp;
mod pack;
mod phone;
mod run;
mod special;
mod store;

use std::process::ExitCode;
use std::time::Duration;

use run::App;
use store::Store;

const USAGE: &str = "polyphemus-mcp                                 MCP server on stdin and stdout, for an agent
polyphemus-mcp link <address> <code> [--name <name>] [--insecure]
polyphemus-mcp setup                           make and upload keys again if needed
polyphemus-mcp status
polyphemus-mcp results                         list the results on this computer
polyphemus-mcp show <id>                       read one
polyphemus-mcp share <id>                      let the agent read one
polyphemus-mcp share --always | --ask          let the agent read all, or ask each time
polyphemus-mcp forget <id>                     delete one
polyphemus-mcp unlink                          leave the account; delete the keys and the access token
polyphemus-mcp unlink --force                  delete them here even if the server does not answer
polyphemus-mcp unlink --delete-account         delete the account too if nothing else could open it
polyphemus-mcp phone pair <address> <code> [--name <name>]
polyphemus-mcp phone address <address>         when the phone's address has changed
polyphemus-mcp phone status                    ask the phone for its tables
polyphemus-mcp phone unpair";

/// Removes `--flag value` (or `--flag`) from the arguments.
fn take(args: &mut Vec<String>, flag: &str, value: bool) -> Result<Option<String>, String> {
    let Some(i) = args.iter().position(|a| a == flag) else { return Ok(None) };
    args.remove(i);
    if !value {
        return Ok(Some(String::new()));
    }
    if i < args.len() { Ok(Some(args.remove(i))) } else { Err(format!("{flag} needs a value")) }
}

fn pretty(v: &serde_json::Value) -> String {
    serde_json::to_string_pretty(v).unwrap_or_default()
}

fn command(app: App, mut args: Vec<String>) -> Result<(), String> {
    let say = |s: &str| eprintln!("{s}");
    let insecure = take(&mut args, "--insecure", false)?.is_some();
    let force = take(&mut args, "--force", false)?.is_some();
    let whole_account = take(&mut args, "--delete-account", false)?.is_some();
    let name = take(&mut args, "--name", true)?.unwrap_or_else(|| "agent".into());
    let args: Vec<&str> = args.iter().map(String::as_str).collect();
    match args.as_slice() {
        ["link", url, code] => {
            app.link(&api::server_url(url, insecure)?, code, &name)?;
            say("Linked");
            app.setup(&say).map_err(|e| format!("{e} {}", run::UNFINISHED))?;
            say("Ready");
        }
        ["setup"] => {
            app.setup(&say)?;
            say("Ready");
        }
        ["status"] => println!("{}", pretty(&app.api()?.get("/v1/me")?)),
        ["results"] => {
            let always = app.share_always()?;
            for (id, v) in app.store.results()? {
                let shared = if always || v["shared"] == true { "open to the agent" } else { "private" };
                println!("{id}  {}  {}  {shared}", v["model"].as_str().unwrap_or("?"), v["state"].as_str().unwrap_or("?"));
            }
        }
        ["show", id] => {
            let v = app.finish(id, Duration::from_secs(45))?;
            let part = ["report", "problem", "state"].into_iter().find(|k| !v[k].is_null()).unwrap_or("state");
            println!("{}", pretty(&v[part]));
        }
        ["share", mode @ ("--always" | "--ask")] => {
            app.store.edit_config(|c| {
                c["share"] = mode.trim_start_matches('-').into();
                Ok(())
            })?;
        }
        ["share", id] => app.set_shared(id)?,
        ["forget", id] => app.forget(id)?,
        ["unlink"] => app.unlink(force, whole_account)?,
        ["phone", "pair", address, code] => {
            phone::pair(&app.store, address, code, &name)?;
            say("Paired. Restart the agent so that it sees the phone.");
        }
        ["phone", "address", address] => phone::set_address(&app.store, address)?,
        ["phone", "status"] => {
            let r = phone::ask(&app.store, serde_json::json!({"op": "tables"}))?;
            println!("{}", r["text"].as_str().unwrap_or_default());
        }
        ["phone", "unpair"] => phone::unpair(&app.store)?,
        _ => return Err(USAGE.into()),
    }
    Ok(())
}

/// Without this, Ctrl-C or a client that stops its server would leave keys or a photo's data.
fn clean_up_when_stopped() -> Result<(), String> {
    use signal_hook::consts::{SIGHUP, SIGINT, SIGTERM};
    let mut signals = signal_hook::iterator::Signals::new([SIGHUP, SIGINT, SIGTERM]).map_err(|e| e.to_string())?;
    std::thread::spawn(move || {
        if let Some(n) = signals.forever().next() {
            store::drop_scratch();
            std::process::exit(128 + n);
        }
    });
    Ok(())
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let run = || {
        if matches!(args.first().map(String::as_str), Some("--help" | "-h" | "help")) {
            println!("{USAGE}");
            return Ok(());
        }
        clean_up_when_stopped()?;
        let app = App { store: Store::open()? };
        if args.is_empty() {
            return mcp::Session::new(app, std::io::BufReader::new(std::io::stdin()), std::io::stdout()).serve();
        }
        command(app, args)
    };
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("{e}");
            ExitCode::FAILURE
        }
    }
}
