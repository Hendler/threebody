#!/usr/bin/env bash
# Publish only the two committed artifacts, without changing branches.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
python3 -B scripts/build_demo.py --check
git diff --exit-code --quiet HEAD -- index.html academic_paper.pdf || {
  echo 'Commit the regenerated HTML and PDF before publishing.' >&2
  exit 1
}

source_commit="$(git rev-parse --verify HEAD)"
empty="$(git hash-object -w --stdin </dev/null)"
tree="$({
  printf '100644 blob %s\t.nojekyll\n' "$empty"
  git ls-tree "$source_commit" -- academic_paper.pdf index.html
} | git mktree)"
message="Publish 3D simulation and paper from $source_commit"
remote_ref=refs/heads/gh-pages
remote="$(git ls-remote --heads origin "$remote_ref")"
if [[ -z "$remote" ]]; then
  commit="$(git commit-tree "$tree" -m "$message")"
else
  git fetch --quiet origin "$remote_ref"
  previous="$(git rev-parse FETCH_HEAD)"
  if [[ "$(git ls-tree --name-only "$previous")" != $'.nojekyll\nacademic_paper.pdf\nindex.html' ]]; then
    echo 'Unexpected content on gh-pages. Inspect the branch before publishing.' >&2
    exit 1
  fi
  if [[ "$(git rev-parse "$previous^{tree}")" == "$tree" ]]; then
    echo 'GitHub Pages already has this version.'
    exit 0
  fi
  commit="$(git commit-tree "$tree" -p "$previous" -m "$message")"
fi
git push origin "$commit:$remote_ref"
