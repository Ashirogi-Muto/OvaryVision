#!/usr/bin/env bash
# compile_manuscript.sh
# End-to-end compilation pipeline enforcing data consistency and clean PDF build.

set -e

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"

echo "========================================================================"
echo "Step 1: Generating data macros, tables, and figure assets from raw data..."
echo "========================================================================"
python3 scripts/generate_manuscript_assets.py

echo "========================================================================"
echo "Step 2: Compiling LaTeX Manuscript (Pass 1 - Generating Aux/Citations)..."
echo "========================================================================"
cd "$PROJECT_ROOT/manuscript"
pdflatex -interaction=nonstopmode -halt-on-error main.tex > /dev/null

echo "========================================================================"
echo "Step 3: Compiling BibTeX Bibliography..."
echo "========================================================================"
bibtex main

echo "========================================================================"
echo "Step 4: Compiling LaTeX Manuscript (Pass 2 - Resolving References)..."
echo "========================================================================"
pdflatex -interaction=nonstopmode -halt-on-error main.tex > /dev/null

echo "========================================================================"
echo "Step 5: Compiling LaTeX Manuscript (Pass 3 - Final Layout Stabilization)..."
echo "========================================================================"
pdflatex -interaction=nonstopmode -halt-on-error main.tex > /dev/null

if [ -f "$PROJECT_ROOT/manuscript/main.pdf" ]; then
    PDF_SIZE=$(du -h "$PROJECT_ROOT/manuscript/main.pdf" | cut -f1)
    PAGE_COUNT=$(pdfinfo "$PROJECT_ROOT/manuscript/main.pdf" 2>/dev/null | grep -i "Pages:" | awk '{print $2}' || echo "N/A")
    echo "========================================================================"
    echo "SUCCESS: Manuscript compiled successfully!"
    echo "Output: $PROJECT_ROOT/manuscript/main.pdf"
    echo "Size: $PDF_SIZE | Pages: $PAGE_COUNT"
    echo "========================================================================"
else
    echo "ERROR: main.pdf was not produced!"
    exit 1
fi
