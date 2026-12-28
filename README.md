# polyphemus-mcp

An MCP server that runs on the user's own computer. It gives an agent two things:

- **Photo analysis.** Face, eye, retina, skin and tongue photos are analysed by the Polyphemus
  service without the service seeing them. The photo and the secret key stay on the computer, and the
  service computes on ciphertext (CKKS, a fully homomorphic encryption scheme).
- **The record on the phone.** Read access, over the local Wi-Fi, to the data in the Polyphemus
  Android app, such as glucose, meals, insulin, sleep and exercise.

Each works without the other.

**Research software, not a medical device.** It is not clinically validated and no output is a
diagnosis. It gives no dosing advice and cannot change anything on the phone.

| Path | Contents |
|---|---|
| `src/` | the MCP server and the command line (Rust) |
| `native/` | `polyembed` (ExecuTorch, runs the embedder) and `polyfhe` (OpenFHE: keys, encryption, decryption) |
| `assets/models.json` | the hashes of the model files this version accepts |
| `assets/yunet/` | YuNet face detector, MIT |
| `tools/` | `build-native.sh`, and `parity.py` (photo preparation against OpenCV, Pillow and SCRFD) |

## Build

Linux on x86-64, with a C++ compiler, CMake, Git, Python 3, `nasm` and Rust 1.89 or later.

```sh
cargo build --release
tools/build-native.sh        # OpenFHE and ExecuTorch, pinned; only photo analysis needs it
```

The two native programs are looked for in `POLYPHEMUS_NATIVE`, beside `polyphemus-mcp`, then in
`native/build/`.

The agent starts `polyphemus-mcp` without arguments, for example from its configuration:

```json
{"mcpServers": {"polyphemus": {"command": "/path/to/polyphemus-mcp"}}}
```

## Photo analysis

The Polyphemus app shows a link code under **Account → Link a device or agent**. An access code works
too.

```sh
polyphemus-mcp link https://server.example ABCDE-FGHJK    # keys: about 160 MB of upload
```

| Command | Effect |
|---|---|
| `link <address> <code> [--name N] [--insecure]` | redeems a link code or an access code, then `setup`; `--insecure` allows plain `http` |
| `setup` | makes a key set and uploads its public part, unless the server holds the current one |
| `status`, `results`, `show <id>` | the account's counters, the results on this computer, one result |
| `share <id>`, `share --always`, `share --ask` | lets the agent read one result, all, or asks each time (default) |
| `forget <id>` | deletes one result, and its job on the server if it is not finished |
| `unlink [--force] [--delete-account]` | removes this computer from the account, which deletes its keys and jobs on the server, then deletes the keys and the token here |

| Tool | Effect |
|---|---|
| `status` | whether the computer is linked, analyses left |
| `list_models`, `model_details` | the server's models, their outputs and test scores |
| `analyze_photo` | takes the path of a photo; uses one analysis |
| `get_result`, `list_results` | one result, under the rule below; ids and states |

- **Consent.** A result is written to this computer first. It is returned to the agent after the
  user accepted a question their MCP client shows (elicitation), or ran `share`. A client without
  elicitation gets the id and those commands. The check is made by this program: an agent that can
  run commands as the user can also run `share` or read the files.
- **Scores.** Each output comes with the test score the server states for it. An output without
  one is named but its value is withheld, and a photo kind for which no output has one (`eye`,
  `external`) is refused before anything is sent. For the face model, race, health groups and visible
  conditions are withheld: the first has no score there, the others are raw scores that only rank
  people against each other.
- **Face photos.** The photo has to show one face, upright and clearly larger than any other. A photo
  with two faces of similar size, a turned face or an unclear one is refused before anything is sent.
  The check can take an animal's face for a person's.
- **Repeats.** A photo already analysed with the same model and answers returns its first result and
  uses no analysis, unless the call says `again`. The results hold a hash of the photo for this.
- **Unlinking.** `unlink` changes nothing if the server does not answer; `--force` then deletes the keys
  and the token here. It also changes nothing if no other device manages the account and the account
  has no recovery key; `--delete-account` then deletes the account too.
- **Model files.** They come from the service, and one of them is a program that runs beside the photo
  and the secret key. `assets/models.json` pins the SHA-256 of each file, and any other file is refused.
  When the service changes a model, this program needs an update.
- **What the server sees.** The time and size of each request, the model, the account, the
  computer's name and its network address. It sees no photo, answer or result.

## The record on the phone

In the app, **Settings → Agent → Computers** switches access on and shows a pairing command. The
computer and the phone have to be on the same Wi-Fi.

```sh
polyphemus-mcp phone pair 192.0.2.10 ABCDE-FGHJK-MNPQR-STVWX
```

| Command | Effect |
|---|---|
| `phone pair <address> <code> [--name N]` | pairs with the phone; the code works once, for ten minutes |
| `phone address <address>` | sets the phone's new address |
| `phone status` | asks the phone for its tables |
| `phone unpair` | deletes the pairing here and on the phone |

| Tool | Effect |
|---|---|
| `phone_tables` | the tables, their columns and the time on the phone |
| `phone_query` | one SQL query on a copy of the record |
| `phone_script` | a Starlark script on the same copy |
| `phone_forecast` | the app's current glucose forecast |
| `phone_photo` | one photo or report photo, by the id a table gives |

- **An agent reads without asking.** Once a computer is paired and access is on, every read is
  answered. An agent that uses a cloud model sends what it reads to that model's provider. The app
  shows this as a warning before pairing, and the warning can be turned off.
- **Read only.** Queries and scripts run in a sandbox on the phone, on a copy. There is no request
  that writes a record, calculates a dose, changes an alarm or controls a sensor.
- **Local.** The phone listens on its Wi-Fi address only, and no server is involved. The connection
  is TLS 1.3. The computer accepts only the key it saw when pairing, and each side proves then that it
  knows the code, so another device on the network cannot take the place of either. The app's
  [`docs/COMPUTERS.md`](https://github.com/0xdeadf1sh/polyphemus-android/blob/main/docs/COMPUTERS.md)
  specifies the protocol.
- **Removal.** The app lists each paired computer with the time of its last read, and removes it.

## Files

`$POLYPHEMUS_HOME`, or `polyphemus-mcp` under `$XDG_DATA_HOME` (default `~/.local/share`), with mode
0700, a directory of its own: the access token, the CKKS keys, the phone's token and key fingerprint, model files and results.
None of it is encrypted at rest. Plaintext inputs and outputs of an analysis are in a temporary
directory there, deleted when it ends. If the program is killed, its next start deletes it. What is read from the phone is not stored.

## Accuracy of the photo preparation

The models expect photos prepared as they were in training. The preparation here is a
reimplementation:

- Against OpenCV 5.1 and Pillow 13 on ten images, the mean absolute difference per channel is at most
  0.19 of 255, the maximum 3.
- The projection, input vector and decoding reproduce the 32 rows of the models' reference files
  (input within 1e-6, decoded values within 1e-9): `REFERENCE=<dir> cargo test -- --ignored specialist_rows`.
- The models were trained with SCRFD's face landmarks; YuNet is used here. On seven portraits its eyes
  and mouth corners are 6% of the eye distance from SCRFD's on average (at most 18%), and the
  embeddings have a cosine of 0.993 to 0.998 with those of SCRFD's crop. A change of one grey level in
  a few pixels gives 0.997 to 0.999.
- The embedder's output has not been compared with the embeddings used in training.
- A photo with a second face of at least a quarter of the largest one's area is refused.

## Licence

MIT, and `assets/yunet/` has its own licence file. The models are downloaded from the service and are
not part of this repository.
