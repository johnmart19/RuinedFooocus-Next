# Private API activity

RF keeps a small in-memory record of API jobs for its own tests and diagnostics:
`app/api_activity.py`. No page or API address shows it. Running and waiting jobs are in the
**Queue** panel, and **Settings → API & Security → Active connections** shows who is connected.

`app/api_runtime.py::Job` reports when a job starts, runs, ends or is cancelled. The record
holds at most 128 jobs for one hour and only their kind, state and times. It never holds a
prompt, document, file name, result, model, user, key or error text, and it is gone when RF
closes.

- **Waiting** includes preparing a queued job.
- **Running** is the work itself, up to the point where the job lets go of its resources.
- Reading the request, sending the result and GPU-only time are not measured.

## Test

```sh
python tools/check_cpu.py
```
