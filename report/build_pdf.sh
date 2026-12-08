#!/bin/sh
# Build the report PDF with LaTeX (TeX Live / TinyTeX, xelatex).
#   sh report/build_pdf.sh             report.md --pandoc--> report.tex (OVERWRITTEN) --xelatex x2--> PDF
#   sh report/build_pdf.sh --tex-only  compiles the existing report.tex as is (keeps hand edits) --xelatex x2--> PDF
# Output: ../IE7275_Project2_Report.pdf. The xelatex log of the last pass is kept at report/build.log.
set -e
cd "$(dirname "$0")"
TEX="${TEX_BIN:-$HOME/Library/TinyTeX/bin/universal-darwin}"
export PATH="$TEX:$PATH"
if [ "$1" != "--tex-only" ]; then
  pandoc report.md -s -o report.tex -H header.tex \
    -V geometry:margin=2cm -V fontsize=10pt -V documentclass=article -V colorlinks=true -V linkcolor=blue
fi
mkdir -p build
xelatex -interaction=nonstopmode -halt-on-error -output-directory=build report.tex > build/pass1.log
xelatex -interaction=nonstopmode -halt-on-error -output-directory=build report.tex > build/pass2.log
grep -o "Output written on .*" build/pass2.log
cp build/report.log build.log
mv build/report.pdf ../IE7275_Project2_Report.pdf
rm -rf build
echo "wrote ../IE7275_Project2_Report.pdf"
