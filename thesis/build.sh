#!/usr/bin/env bash
# Build the thesis from the Markdown chapters.
#   ./build.sh            -> thesis/out/thesis.docx  (open in Word; apply the department template there)
#   ./build.sh pdf        -> thesis/out/thesis.pdf   (needs a LaTeX engine; brew install --cask mactex-no-gui)
# Needs pandoc:  brew install pandoc
# Order: title page, declaration, abstract, özet, contents, abbreviations, chapters 1-8, references, appendices.
# In Word, right-click the table of contents -> Update Field once after building.
set -euo pipefail
cd "$(dirname "$0")"
tmp=out/.build
mkdir -p "$tmp"

fmt="${1:-docx}"
if [ "$fmt" = "pdf" ]; then
    printf '\n```{=latex}\n\\newpage\n```\n\n' > "$tmp/break.md"
    printf '\n```{=latex}\n\\tableofcontents\n```\n\n' > "$tmp/toc.md"
else
    printf '\n```{=openxml}\n<w:p><w:r><w:br w:type="page"/></w:r></w:p>\n```\n\n' > "$tmp/break.md"
    cat > "$tmp/toc.md" <<'XML'

```{=openxml}
<w:p><w:pPr><w:pStyle w:val="TOCHeading"/></w:pPr><w:r><w:t>Contents</w:t></w:r></w:p>
<w:p><w:r><w:fldChar w:fldCharType="begin" w:dirty="true"/></w:r><w:r><w:instrText xml:space="preserve"> TOC \o "1-3" \h \z \u </w:instrText></w:r><w:r><w:fldChar w:fldCharType="separate"/></w:r><w:r><w:t>Right-click here and choose Update Field.</w:t></w:r><w:r><w:fldChar w:fldCharType="end"/></w:r></w:p>
```

XML
fi
# The notes on how each reference was checked are for us, not for the reader.
awk '/^## Verification notes/{exit} /^Every entry below was checked/{skip=1} skip&&/^$/{skip=0;next} !skip' references.md \
    | perl -0pe 's/\s*\[(?:Crossref|OpenAlex|arXiv|PDF|web)\b[^\]]*\]//g' > "$tmp/references.md"

parts=(front/01_title.md front/02_declaration.md chapters/00_abstract.md front/04_ozet.md "$tmp/toc.md" glossary.md
       chapters/0[1-8]_*.md "$tmp/references.md" chapters/09_appendix_*.md)
files=()
for p in "${parts[@]}"; do
    [ ${#files[@]} -gt 0 ] && files+=("$tmp/break.md")
    files+=("$p")
done
common=(--from markdown+tex_math_dollars --resource-path=.:figures
        --metadata title="Lightweight Multi-Task Deep Learning and Explainable AI for Automated Fruit Sorting on Edge Devices"
        --metadata lang=en)
if [ "$fmt" = "pdf" ]; then
    pandoc "${common[@]}" --pdf-engine=xelatex -V geometry:margin=2.5cm -V mainfont="Times New Roman" \
        "${files[@]}" -o out/thesis.pdf
else
    pandoc "${common[@]}" "${files[@]}" -o out/thesis.docx
fi
echo "wrote thesis/out/thesis.$fmt  (${parts[*]##*/})"
