#!/bin/sh
# Puts together a JSS submission: manuscript, source of the released package, and the
# replication materials, run in a clean environment with the package from PyPI.
# Usage: paper/jss/package_submission.sh OUTPUT_FOLDER   (needs uv, tectonic and zip)
set -eu
version=0.2.0
root=$(cd "$(dirname "$0")/../.." && pwd)
mkdir -p "$1"
out=$(cd "$1" && pwd)
replication="$out/replication"
mkdir -p "$replication"

cp "$root/paper/jss/replication.py" "$root/scripts/benchmark_jobs.py" \
  "$root/tests/fixtures/mendez2020_stata.csv" "$replication/"
cat > "$replication/requirements.txt" <<EOF
convergence-clubs==$version
matplotlib==3.11.2
numpy==2.5.3
pandas==3.0.6
EOF
cat > "$replication/README.txt" <<'EOF'
Replication materials

  pip install -r requirements.txt
  python replication.py

replication.py          reproduces the results and the four figures, and stops if one differs
replication_output.txt  what it prints
figures/                the figures it writes
mendez2020_stata.csv    data and Stata classifications of Mendez (2020), MIT license
benchmark_jobs.py       the timings, which depend on the computer (about two minutes)

Run with Python 3.12 on macOS (arm64). The bootstrap uses a fixed seed.
EOF
cd "$replication"
uv run --no-project --python 3.12 --with-requirements requirements.txt \
  python replication.py > replication_output.txt
cd "$out"
zip -qr replication.zip replication
uv run --no-project --with pip python -m pip download -q --no-deps --no-binary :all: \
  "convergence-clubs==$version" -d "$out"
tectonic -o "$out" "$root/paper/jss/convergence-clubs.tex"
