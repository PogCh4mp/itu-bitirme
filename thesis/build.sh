#!/usr/bin/env bash
# Build the thesis from the Markdown chapters.
#   ./build.sh            -> thesis/out/thesis.docx  (open in Word; apply the department template there)
#   ./build.sh pdf        -> thesis/out/thesis.pdf   (needs a LaTeX engine; brew install --cask mactex-no-gui)
# Needs pandoc:  brew install pandoc
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p out
chapters=(chapters/0[0-9]_*.md)
[ -f references.md ] && chapters+=(references.md)
common=(--from markdown+tex_math_dollars --toc --resource-path=.:figures
        --metadata title="Lightweight Multi-Task Deep Learning and Explainable AI for Automated Fruit Sorting on Edge Devices"
        --metadata lang=en)
if [ "${1:-docx}" = "pdf" ]; then
    pandoc "${common[@]}" --pdf-engine=xelatex -V geometry:margin=2.5cm -V mainfont="Times New Roman" \
        "${chapters[@]}" -o out/thesis.pdf
else
    pandoc "${common[@]}" "${chapters[@]}" -o out/thesis.docx
fi
echo "wrote thesis/out/thesis.${1:-docx}  (chapters: ${chapters[*]})"
