# Startup timing evidence

How long RF takes from launch to a ready server, and how to measure it. Behaviour of
the launcher and updater is in [Startup](startup.md).

## How to measure

Run the launcher (`RuinedFooocus.bat`, or the shell launcher on Linux/WSL) in a new
process from an unrelated working directory with
`--cpu --offline --skip-dependency-install`, a private empty data directory and
profile, model preload off and an unused localhost port. Do not install packages,
download models or run inference. Record each stage below, stop only your own process
tree after HTTP 200, and repeat three times on the same profile (the first run on a
fresh profile is slower; OS caches are not purged).

HTTP 200 means the server is ready; it does not cover a rendered browser page or
optional model and metadata readiness. Physical double-click, shell association and
Windows Terminal appearance are not covered by this method.

## Current results

Windows 11, Python 3.12, Gradio 6.31, CPU mode, warm profile, three runs:

| Stage                             |      p50 |       p95 |
| --------------------------------- | -------: | --------: |
| `cmd.exe` process creation        |  2.14 ms |   2.17 ms |
| Hidden console allocated          | 29.16 ms |  29.48 ms |
| First launcher stdout             | 32.13 ms |  40.56 ms |
| First Python stdout               | 87.59 ms |  91.22 ms |
| Environment preparation announced | 98.18 ms | 101.90 ms |
| Web UI import announced           |  2.934 s |   2.997 s |
| Server URL printed                | 16.677 s |  16.869 s |
| Localhost `/` HTTP 200            | 17.446 s |  17.698 s |

A fresh profile reaches HTTP 200 in about 23 s. First feedback arrives well within a
second; most of the time is spent after the Web UI import, which is where any further
optimization has to be profiled.

Ubuntu on WSL (Python 3.14, shell launcher, a source path with spaces and non-ASCII
characters): first status in 30–36 ms, HTTP 200 in 13.9 s on a fresh profile and
8.9 s warm. This is not a measurement of native Linux or Debian.

**Updater.** The online update check prints status immediately and stops its Git
fetch at a 10-second deadline, then continues startup (about 10.2 s against an
unresponsive remote, 0.3 s against a healthy local remote, under 0.1 s offline).

## How to test

`python tools/check_cpu.py test_launchers.py test_startup_updates.py test_startup_speed.py` covers interpreter
precedence, paths with spaces and non-ASCII characters, argument preservation,
unbuffered output, exit-code propagation and the update deadline.
