# Uploading this tree to GitHub

These are the steps to publish `HAC-PPO-Edge` as its own repository. **Nothing here has been
executed** — the commands are listed for the maintainer to run, in order, from the repository root
(the directory that contains this `README.md`).

## 0. Pre-flight checks

```bash
# 1. nothing above 100 MB, whole tree well under 500 MB
find . -type f -size +100M
du -sh .

# 2. no build products or generated caches
git status --porcelain | grep -E '__pycache__|\.venv|\.aux|\.log|\.pdf$|\.docx$' || echo clean

# 3. no credentials: this must return nothing (no password environment variable,
#    no retired board account name, no example.com address)
grep -rIn 'HIL_' . | grep -i pass || echo ok
grep -rIn 'example\.com' . || echo ok
grep -rIn -E '[0-9]{1,3}\.[0-9]{1,3}\.[0-9]{1,3}\.[0-9]{1,3}' --include='*.py' --include='*.sh' . \
    | grep -v -E '127\.0\.0\.1|0\.0\.0\.0|255\.255|10\.0\.0|192\.168' || echo ok
```

## 1. Create an empty repository

Create `HAC-PPO-Edge` on GitHub **without** a README, LICENSE or .gitignore (this tree already has
its own), and copy the clone URL.

## 2. Initialise and commit

```bash
git init -b main
git add .
git commit -m "HAC-PPO edge deployment: measurements, drivers and paper sources"
```

## 3. Attach the remote and push

```bash
git remote add origin git@github.com:<account>/HAC-PPO-Edge.git
# or: git remote add origin https://github.com/<account>/HAC-PPO-Edge.git
git push -u origin main
```

Use an SSH key or a personal access token; nothing in this tree should ever need a password to be
stored.

## What is deliberately not in this tree

| Excluded | Why |
|---|---|
| `.venv/`, `__pycache__/`, `.texbuild/` | generated, machine-specific |
| `*.aux`, `*.log`, `*.out`, `*.spl` | LaTeX intermediates |
| `*.pdf`, `*.docx` | build products; the journal PDFs are large and are not versioned here |
| raw instrument logs (`raw/*.log`, `*_server.log`) | bulk text, not needed to rebuild any figure |
| videos and GIFs (`demo/`, `outputs/`) | size, and not part of the deployment claim |
| `outputs/v1`, `outputs/v2` and earlier report drafts | superseded |
| review reports | internal |
| the su/sudo password helpers | they existed only to reach a specific board account; authentication is now key-based and the board address comes from `HIL_HOST` / `HIL_USER` |

## Before publishing

* Add a LICENSE file once the authors have decided on one; the README currently states that the
  license is to be determined, which means no rights are granted yet.
* Confirm that the funding statement and the two corresponding-author e-mail addresses in `paper/`
  are the ones you want public.
* Check that `data/raw/` contains measurements only (CSV/JSON), never board logs.
