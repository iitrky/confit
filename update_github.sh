#!/usr/bin/env bash
# Makes https://github.com/iitrky/confit match this folder exactly (adds, updates and deletes files).
# Run once from inside the unzipped confit folder, in Git Bash (Windows) or a terminal (Linux, macOS).
set -e
URL=https://github.com/iitrky/confit.git
[ -d .git ] || git init -q -b main
git remote get-url origin >/dev/null 2>&1 || git remote add origin "$URL"
git fetch -q origin main
git reset -q --soft origin/main          # keep this folder's files, take GitHub history
git add -A                               # stage additions, changes and deletions
git commit -m "Complete CONFIT implementation: code, data, results, docs" || echo "nothing to change"
git push origin HEAD:main
echo "GitHub repository now matches this folder."
