---
name: verify
description: Check a RuinedFooocus change in the running app, on the processor and with throwaway data. Use once for a finished change that the user can see or click, or when asked to try something in the app; not for every commit.
---

# Try a change in the running app

Go through the part that changed, once, then try one thing there that should fail (a missing
model, an empty field, a stopped job). Several commits of one change need
this once, at the end. Skip it for guides, tests, tools and code whose effect the tests show.

## Start

The app must not touch the user's settings, models or outputs, so it gets its own data folder:

```bash
mkdir -p tmp/verify-7884
RF_DATA_DIR="$PWD/tmp/verify-7884" venv/Scripts/python.exe launch.py --cpu --offline \
  --skip-dependency-install --backend-only --nobrowser --port 7884 > tmp/verify-7884/server.log 2>&1
```

- Run it in the background and wait for `RF_SERVER_READY` in the log, about 10 seconds. If the
  port or its folder is taken, another session is using it: choose another port and name the
  folder after it.
- In Git Bash on Windows, write the folder as `$(cygpath -w "$PWD/tmp/verify-7884")`.
- On Linux the interpreter is `venv/bin/python`. In a fresh clone create it with
  `python -m venv venv` and leave out `--offline --skip-dependency-install` once: the first start
  installs several GB.
- The page comes from `frontend/dist`: after a change in `frontend/src`, run `npx vite build` in
  `frontend/` first (`npm ci` before that in a fresh clone).

## Look

Open `http://127.0.0.1:7884` in the built-in or a headless browser, never in the user's own. Take
a screenshot of the changed part, and read the console and `server.log` for errors. For a server
change, call its route under `/api/v1/` as well.

This start has no models and no GPU. A change to generation, chat answers or speed needs a real
run with an installed model; without one, report it as not checked. The desktop window
(`frontend/src-tauri`) has its own rules for files and links, so check changes there in the built
app, not only in the browser.

## Finish

Stop the process you started, by its id, and delete the folder you made for it, not one of another
session. Report what you did, what you saw and what you could not check.
