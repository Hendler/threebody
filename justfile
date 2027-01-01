set shell := ["bash", "-eu", "-o", "pipefail", "-c"]

example-config:
  mkdir -p results/manual
  cargo run -p threebody-cli -- example-config --out results/manual/config.json

example-ic:
  mkdir -p results/manual
  cargo run -p threebody-cli -- example-ic --preset three-body --out results/manual/ic.json

simulate:
  mkdir -p results/manual
  cargo run -p threebody-cli -- simulate --config results/manual/config.json --output results/manual/traj.csv --steps 100 --dt 0.01

simulate-ic:
  mkdir -p results/manual
  cargo run -p threebody-cli -- simulate --config results/manual/config.json --ic results/manual/ic.json --output results/manual/traj.csv --steps 100 --dt 0.01

simulate-em:
  mkdir -p results/manual
  cargo run -p threebody-cli -- simulate --config results/manual/config.json --output results/manual/traj_em.csv --steps 100 --dt 0.01 --em

discover:
  mkdir -p results/manual
  cargo run -p threebody-cli -- discover --solver stls --input results/manual/traj.csv --sidecar results/manual/traj.json --out results/manual/top_equations.json

gif input="results/manual/traj.csv" output="results/manual/threebody.gif" size="640" fps="30" stride="1" trail="20":
  python3 scripts/render_gif.py --input "{{input}}" --output "{{output}}" --size {{size}} --fps {{fps}} --stride {{stride}} --trail {{trail}}

quickstart steps="200":
  #!/usr/bin/env bash
  set -euo pipefail
  ts="$(date +%Y%m%d_%H%M%S)"
  out="results/quickstart_${ts}"
  mkdir -p "$out"

  echo "Preflight: checking LLM connectivity (fails fast if misconfigured)"
  cargo run -p threebody-cli -- llm-check

  echo "Running quickstart: out_dir=$out steps={{steps}} max_iters=10 llm_mode=auto require_llm=true"
  cargo run -p threebody-cli -- quickstart --out-dir "$out" --steps "{{steps}}" --max-iters 10 --require-llm

  echo "Quickstart complete: $out"

quickstart-autoresearch steps="200" max_iters="3":
  #!/usr/bin/env bash
  set -euo pipefail
  steps="{{steps}}"
  max_iters="{{max_iters}}"
  steps="${steps#steps=}"
  max_iters="${max_iters#max_iters=}"
  scripts/autoresearch_eval.sh --steps "$steps" --max-iters "$max_iters"

quickstart10 steps="200":
  #!/usr/bin/env bash
  set -euo pipefail
  steps="{{steps}}"

  echo "Running 10 quickstarts: steps=${steps} max_iters=10 llm_mode=auto"
  echo "Preflight: checking LLM connectivity (fails fast if misconfigured)"
  cargo run -p threebody-cli -- llm-check
  for i in $(seq 1 10); do
    ts="$(date +%Y%m%d_%H%M%S)"
    out="results/quickstart_${ts}_${i}"
    echo "Run $i/10: out_dir=$out"
    cargo run -p threebody-cli -- quickstart --out-dir "$out" --steps "$steps" --max-iters 10 --require-llm
  done

  cargo run -p threebody-cli -- findings --results-dir results --out-tex results/findings.tex

findings:
  cargo run -p threebody-cli -- findings --results-dir results --out-tex results/findings.tex

llm-check:
  cargo run -p threebody-cli -- llm-check

test:
  cargo test

bench:
  cargo bench

legacy-paper:
  mkdir -p results/legacy-paper
  PATH="$PATH:/Library/TeX/texbin" pdflatex -halt-on-error -interaction=nonstopmode -output-directory=results/legacy-paper docs/archive/academic_paper.tex

# Use the Lean standard library, with one compiler thread per file.
proof:
  #!/usr/bin/env bash
  set -euo pipefail
  cd formal
  export LEAN_PATH=../results/formal
  mkdir -p "$LEAN_PATH"
  for unit in Dependence Separation Four Plane Detector Mass Range Omission Shared Shape Lineup Focus Audit Tide Curve OrbitStep Wave OneBit Spin Mask Forecast Pulse FourReadings Moment Direction ShortPulse LongPulse Perfect Camera; do
    lean -j1 -DwarningAsError=true -o "$LEAN_PATH/$unit.olean" "$unit.lean"
  done
  lean -j1 -DwarningAsError=true "$PWD/Grasse.lean"
  lean -j1 -DwarningAsError=true "$PWD/Enclosures.lean"
  lean -j1 -DwarningAsError=true "$PWD/WaveCheck.lean"
  lean -j1 -DwarningAsError=true Check.lean

# Rebuild the single offline file with the same model as the Python experiment.
demo:
  python3 -B scripts/build_demo.py

# Keep the one-page notes and the interactive experiments in sync.
paper: demo
  #!/usr/bin/env bash
  set -euo pipefail
  export PATH="$PATH:/Library/TeX/texbin"
  mkdir -p results/pair-paper
  python3 -B scripts/paper_data.py > results/pair-paper/values.tex
  for source in academic_paper.tex docs/detector.tex docs/first-lineup.tex docs/moving-plane.tex docs/lunar-forecast.tex docs/shared-gravity.tex; do
    pdflatex -halt-on-error -interaction=nonstopmode -output-directory=results/pair-paper "$source"
    name=$(basename "$source" .tex)
    grep -q '(1 page,' "results/pair-paper/$name.log" || { echo "Expected a single page for $name" >&2; exit 1; }
  done
  cp results/pair-paper/{academic_paper,moving-plane,lunar-forecast,shared-gravity}.pdf .
  cp results/pair-paper/{detector,first-lineup}.pdf docs/

pair-paper: paper

# Run explicitly after committing the regenerated lab and all nine PDFs.
publish:
  bash scripts/publish_pages.sh

# The earlier angle measurement experiment remains reproducible.
spin-paper:
  #!/usr/bin/env bash
  set -euo pipefail
  export PATH="$PATH:/Library/TeX/texbin"
  mkdir -p results/pair-paper
  python3 -B scripts/spin_data.py > results/pair-paper/spin-values.tex
  pdflatex -halt-on-error -interaction=nonstopmode -output-directory=results/pair-paper docs/archive/four-readings.tex
  grep -q '(1 page,' results/pair-paper/four-readings.log
  cp results/pair-paper/four-readings.pdf docs/archive/

# Build the three longer research manuscripts with stable cross-references.
manuscripts:
  #!/usr/bin/env bash
  set -euo pipefail
  export PATH="$PATH:/Library/TeX/texbin"
  mkdir -p results/manuscripts
  for name in first-syzygy steering precession; do
    for pass in 1 2; do
      pdflatex -halt-on-error -interaction=nonstopmode -output-directory=results/manuscripts "docs/$name.tex"
    done
    if grep -Eq 'Overfull|undefined references|undefined citations|Rerun to get' "results/manuscripts/$name.log"; then
      echo "Unresolved typesetting problem in $name" >&2
      exit 1
    fi
  done
  cp results/manuscripts/{first-syzygy,steering,precession}.pdf docs/
