#!/usr/bin/env bash
# Publish only the committed page and nine PDFs, without changing branches.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
python3 -B scripts/build_demo.py --check
artifacts=(index.html academic_paper.pdf lunar-forecast.pdf moving-plane.pdf shared-gravity.pdf)
papers=(detector.pdf first-lineup.pdf first-syzygy.pdf precession.pdf steering.pdf)
git diff --exit-code --quiet HEAD -- "${artifacts[@]}" "${papers[@]/#/docs/}" || {
  echo 'Commit the regenerated HTML and all nine PDFs before publishing.' >&2
  exit 1
}

source_commit="$(git rev-parse --verify HEAD)"
empty="$(git hash-object -w --stdin </dev/null)"
paper_tree="$(git ls-tree "$source_commit:docs" -- "${papers[@]}" | git mktree)"
tree="$({
  printf '040000 tree %s\tdocs\n' "$paper_tree"
  printf '100644 blob %s\t.nojekyll\n' "$empty"
  git ls-tree "$source_commit" -- "${artifacts[@]}"
} | git mktree)"
legacy=$'.nojekyll\nacademic_paper.pdf\nindex.html'
lunar="$legacy"$'\nlunar-forecast.pdf'
previous_set="$lunar"$'\nshared-gravity.pdf'
four="$lunar"$'\nmoving-plane.pdf\nshared-gravity.pdf'
seven=$'.nojekyll\nacademic_paper.pdf\ndocs/first-syzygy.pdf\ndocs/precession.pdf\ndocs/steering.pdf\nindex.html\nlunar-forecast.pdf\nmoving-plane.pdf\nshared-gravity.pdf'
eight="${seven/docs\/first-syzygy/$'docs/first-lineup.pdf\ndocs/first-syzygy'}"
expected="${eight/docs\/first-lineup/$'docs/detector.pdf\ndocs/first-lineup'}"
if [[ "$(git ls-tree -r --name-only "$tree")" != "$expected" ]]; then
  echo 'Missing a committed page or paper. Check the source branch.' >&2
  exit 1
fi
message="Publish the three-body lab and nine papers from $source_commit"
remote_ref=refs/heads/gh-pages
remote="$(git ls-remote --heads origin "$remote_ref")"
if [[ -z "$remote" ]]; then
  commit="$(git commit-tree "$tree" -m "$message")"
else
  git fetch --quiet origin "$remote_ref"
  previous="$(git rev-parse FETCH_HEAD)"
  contents="$(git ls-tree -r --name-only "$previous")"
  if [[ "$contents" != "$legacy" && "$contents" != "$lunar" &&
        "$contents" != "$previous_set" && "$contents" != "$four" && "$contents" != "$seven" &&
        "$contents" != "$eight" && "$contents" != "$expected" ]]; then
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
