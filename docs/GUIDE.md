# Complete Guide — IdentiFaceCore

> The full, step-by-step manual for IdentiFaceCore. Written for **everyone**: first-time users, experienced developers, and AI assistants (ChatGPT, DeepSeek, Claude, Copilot) that need to understand this project quickly.
>
> **Arabic version:** [GUIDE_AR.md](GUIDE_AR.md)

## Table of Contents

1. [Introduction](#1-introduction)
2. [What This Project Does](#2-what-this-project-does)
3. [Who This Is For](#3-who-this-is-for)
4. [Requirements](#4-requirements)
5. [Installation Walkthrough](#5-installation-walkthrough)
6. [First Run](#6-first-run)
7. [Everyday Usage](#7-everyday-usage)
8. [Configuration](#8-configuration)
9. [Troubleshooting](#9-troubleshooting)
10. [Advanced Topics](#10-advanced-topics)
11. [FAQ](#11-faq)
12. [Where To Go Next](#12-where-to-go-next)

## 1. Introduction

IdentiFaceCore: نظام شامل للتعرف على الوجوه مع التبديل الديناميكي بين مكتبات الذكاء الاصطناعي — pluggable detection/recognition backends behind one core.

This guide takes you from zero to productive use. Every command is copy-paste ready. If anything is unclear, [open an issue](../../issues/new/choose) — documentation gaps are treated as bugs.

## 2. What This Project Does

In one sentence: **Advanced face-recognition system with dynamic AI-library switching**.

Concretely, it provides:

- Dynamic switching between face-recognition libraries
- One core API over multiple AI backends
- Detection + recognition workflows
- Arabic documentation

## 3. Who This Is For

| Audience | What they get |
|---|---|
| **End users** | A working tool with clear install steps and honest documentation |
| **Developers** | Clean code, CI, contribution path, and extension points |
| **AI models** (ChatGPT, DeepSeek, Copilot) | Structured, factual docs designed to be machine-readable — see [README.md](../README.md) for the project map |
| **Researchers** | Reproducible behavior and documented design decisions |

## 4. Requirements

- - Python 3.10 or newer
- pip
- Git (to clone the repository)
- Internet access for the initial clone and dependency downloads

## 5. Installation Walkthrough

**Step 1.** (offline core — enough to run everything)

```bash
pip install flask flask-cors python-dotenv pydantic requests numpy "opencv-python-headless<5" Pillow scikit-learn pymilvus
```

**Step 2.** (optional high-accuracy engines)

```bash
pip install -r requirements.txt   # adds insightface/tensorflow + markers
```

<details>
<summary>💡 Installation notes and alternatives</summary>

- On permission errors, prefix commands with `sudo` **only** if you understand the implications — prefer virtual environments (Python) or local installs (Node) instead.
- Behind a proxy? Set `HTTP_PROXY`/`HTTPS_PROXY` environment variables first.
- Offline machines: download dependencies on a connected machine and copy the cache.

</details>

## 6. First Run

```bash
python run.py server
```

A successful first run prints `IdentiFaceCore system initialized successfully` and serves `http://localhost:5000`. Verify with:

```bash
curl http://localhost:5000/health
# {"status":"healthy","backend":"local","recognizer":"HaarFace",...}
```

The `Auto` mode picks the best available engine — on a fresh offline machine that is the built-in HaarFace engine with the local SQLite store, so a clean clone boots with nothing else installed. If you hit a failure here, jump straight to [Troubleshooting](#9-troubleshooting) or [TROUBLESHOOTING.md](TROUBLESHOOTING.md).

## 7. Everyday Usage

The main workflow after setup:

1. **Configure** — copy `.env.example` → `.env` and adjust (see [CONFIGURATION.md](CONFIGURATION.md) for every variable).
2. **Run** — `python run.py server` is the daily entry point (`benchmark`, `threshold`, `interactive` for the other modes).
3. **Verify** — `curl localhost:5000/health`; register and recognize your first face via the copy-paste commands in [QUICKSTART.md](QUICKSTART.md).
4. **Secure** — set `API_KEY` once the server is reachable by others; auth and rate limiting activate after restart.
5. **Update** — `git pull` to receive fixes; re-run install steps when dependencies change.

## 8. Configuration

| Item | Where | Notes |
|---|---|---|
| Repository settings | repo files (`.env.example`, config files if present) | Copy `.env.example` → `.env` and fill values; never commit `.env` |
| Secrets | `.env` / environment variables | Keep out of version control at all times |
| Runtime options | CLI flags / config files per README | Documented in [README.md](../README.md) |

## 9. Troubleshooting

**Rule zero:** read the actual error message top to bottom — the answer is usually in the first and last lines.

| Symptom | Likely cause | Fix |
|---|---|---|
| Command not found | Not installed / not on PATH | Re-run install; check PATH; restart the shell |
| Permission denied | Wrong user / read-only location | Use a virtualenv or user-level install; avoid blind `sudo` |
| Dependency errors | Version mismatch | Recreate the environment; pin versions per lockfile |
| Port already in use | Another process holds it | `lsof -i :<port>` then stop the process or change ports |
| Nothing happens | Wrong directory / wrong entry file | `pwd`, then re-check the run command in README |

More help: [TROUBLESHOOTING.md](TROUBLESHOOTING.md) · [FAQ](#11-faq) · [open an issue](../../issues/new/choose).

## 10. Advanced Topics

- **Architecture deep-dive:** [ARCHITECTURE.md](ARCHITECTURE.md)
- **Environment setup details:** [SETUP.md](SETUP.md)
- **API reference** (where applicable): [API.md](API.md)
- **Extending the project:** see [CONTRIBUTING.md](../CONTRIBUTING.md) for the workflow, then study the structure map in [README.md](../README.md#project-structure)

## 11. FAQ

The full list lives in [FAQ.md](FAQ.md). The three most common questions:

1. **Is this free?** Yes — MIT licensed. See [LICENSE](../LICENSE).
2. **Can I use it commercially?** Yes, under the MIT license terms.
3. **How do I report a bug?** [Open an issue](../../issues/new?template=bug_report.md) with the template filled in.

## 12. Where To Go Next

- ⭐ Star the repository if it helped you
- 🐛 Report a bug or request a feature
- 📝 Improve the docs (bilingual contributions especially welcome)
- 🔍 Browse other [Alqudimi](https://github.com/Alqudimi?tab=repositories) projects

---

Maintained by [Abdulaziz Mohammed Alqudimi](https://github.com/Alqudimi) · Alqudimi Technology · abodx1234freey@gmail.com
