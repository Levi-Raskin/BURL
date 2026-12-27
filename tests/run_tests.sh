#!/usr/bin/env bash
# Usage: tests/run_tests.sh /path/to/burl [examples_dir]
# Runs BURL on the example data and on deliberately broken inputs, and checks the results and error messages.

set -u
BURL="${1:?usage: run_tests.sh /path/to/burl [examples_dir]}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
EX="$(cd "${2:-$HERE/../examples}" 2>/dev/null && pwd)" || { echo "Cannot find the examples folder"; exit 2; }
DATA="$EX/great_ape_perikymata.csv"
TREE="$EX/great_ape_tree.txt"
BURL="$(cd "$(dirname "$BURL")" && pwd)/$(basename "$BURL")"
[ -f "$DATA" ] && [ -f "$TREE" ] || { echo "Cannot find the example files in $EX"; exit 2; }

W="$(mktemp -d)"
trap 'rm -rf "$W"' EXIT
cd "$W" || exit 2

pass=0
failed=0
report() { echo "FAIL: $1"; [ -n "${2:-}" ] && echo "      $2"; sed 's/^/      | /' "$W/out.txt" | tail -8; failed=$((failed + 1)); }

# ok NAME [-- expected text ...] COMMAND...   (exit 0, and the output contains every expected text)
# bad NAME EXPECTED_TEXT COMMAND...           (exit 1, not a crash, and the output contains EXPECTED_TEXT)
ok() {
    local name="$1"; shift
    local expect=()
    if [ "${1:-}" = "--" ]; then shift; while [ "$#" -gt 0 ] && [ "$1" != "--" ]; do expect+=("$1"); shift; done; shift; fi
    "$@" > "$W/out.txt" 2>&1
    local code=$?
    if [ "$code" -ne 0 ]; then report "$name" "exit code $code, expected 0"; return; fi
    for e in "${expect[@]+"${expect[@]}"}"; do
        grep -qF -- "$e" "$W/out.txt" || { report "$name" "output does not contain: $e"; return; }
    done
    pass=$((pass + 1))
}
bad() {
    local name="$1" expect="$2"; shift 2
    "$@" > "$W/out.txt" 2>&1
    local code=$?
    if [ "$code" -ne 1 ]; then report "$name" "exit code $code, expected 1 (an error message, not a crash)"; return; fi
    grep -qF -- "$expect" "$W/out.txt" || { report "$name" "message does not contain: $expect"; return; }
    pass=$((pass + 1))
}
run() { "$BURL" "$@"; }
short=(-n 400 -p 200 -s 10)

# ---- example data -------------------------------------------------------------------------------------------
mkdir ex && cd ex
ok "example run" -- "Data: 8 taxa, 110 specimens, 8 traits" "MCMC finished" -- run -i "$DATA" -it "$TREE" -o out "${short[@]}"
head -1 out_Outfile.tsv | grep -qF 'evo_vcv_(Decile_3,Decile_4)' && head -1 out_Outfile.tsv | grep -qF 'Pan_paniscus_mean_Buccal_decile_10_cervical' \
    && pass=$((pass + 1)) || { echo "FAIL: trace columns do not carry the trait names"; failed=$((failed + 1)); }
grep -qF 'BURL version' out_log.txt && grep -qF 'Traits (8)' out_log.txt && ! grep -qi 'seed' out_log.txt \
    && pass=$((pass + 1)) || { echo "FAIL: log is missing the version or data summary"; failed=$((failed + 1)); }
ok "overwrite warning" -- "already exist and will be overwritten" -- run -i "$DATA" -it "$TREE" -o out "${short[@]}"
ok "shared model" -- "MCMC finished" -- run -i "$DATA" -it "$TREE" -o shared "${short[@]}" -sharedIntraspecific
head -1 shared_Outfile.tsv | grep -qF 'intra_vcv_(Decile_3,Decile_3)' && pass=$((pass + 1)) || { echo "FAIL: shared-model trace columns"; failed=$((failed + 1)); }
cd ..

TIMEOUT=""; command -v timeout > /dev/null && TIMEOUT=timeout; [ -z "$TIMEOUT" ] && command -v gtimeout > /dev/null && TIMEOUT=gtimeout
if [ -n "$TIMEOUT" ]; then
    mkdir defaults && cd defaults
    $TIMEOUT 3 "$BURL" -i "$DATA" -it "$TREE" -o d > "$W/out.txt" 2>&1
    grep -qF 'Not given on the command line' "$W/out.txt" && pass=$((pass + 1)) || report "default chain length warning" "no warning when -n is left out"
    cd ..
fi

# ---- marginal likelihood on a small subset (4 taxa, 2 traits) ------------------------------------------------
awk -F, -v OFS=, 'NR == 1 || ($1 ~ /^(Pan_paniscus|Pan_troglodytes|Pongo_abelii|Pongo_pygmaeus)$/ && ($2 != "NA" || $3 != "NA")) {print $1, $2, $3}' "$DATA" > small.csv
mkdir ml && cd ml
ok "marginal likelihood" -- "log marginal likelihood (Chib's method):" "Monte Carlo standard error" "left out of the analysis" -- \
    run -i ../small.csv -it "$TREE" -o ml -n 20000 -p 10000 -s 20 -marginalLikelihood
grep -qF 'Marginal Likelihood MC std. error' ml_log.txt && pass=$((pass + 1)) || { echo "FAIL: log has no marginal likelihood standard error"; failed=$((failed + 1)); }
ok "marginal likelihood, shared" -- "log marginal likelihood (Chib's method):" -- \
    run -i ../small.csv -it "$TREE" -o mls -n 20000 -p 10000 -s 20 -marginalLikelihood -sharedIntraspecific
cd ..

# ---- trees that must be accepted ------------------------------------------------------------------------------
sed 's/$/\r/' "$TREE" > tree_crlf.tre
{ echo; echo; cat "$TREE"; } > tree_blank_first.tre
{ printf '[&R] '; cat "$TREE"; } > tree_comment.tre
sed 's/):/)95:/g' "$TREE" > tree_support.tre
sed 's/,/, /g' "$TREE" > tree_spaces.tre
for t in crlf blank_first comment support spaces; do
    ok "tree accepted: $t" run -i "$DATA" -it "tree_$t.tre" -o "t_$t" "${short[@]}"
done

# ---- trees that must be refused with a clear message -----------------------------------------------------------
sed 's/:[0-9.]*//g' "$TREE" > tree_nobl.txt
bad "tree without branch lengths" "branch length" run -i "$DATA" -it tree_nobl.txt -o x "${short[@]}"
{ printf '#NEXUS\nbegin trees;\n tree t1 = '; cat "$TREE"; printf '\nend;\n'; } > tree_nexus.nex
bad "NEXUS tree" "NEXUS" run -i "$DATA" -it tree_nexus.nex -o x "${short[@]}"
echo '(((Gorilla_beringei:2,Gorilla_gorilla:2,Homo_sapiens:2):3,(Neanderthal:1,Pan_paniscus:1):4):1,(Pan_troglodytes:3,Pongo_abelii:2):1,Pongo_pygmaeus:5);' > tree_poly.txt
bad "tree with a polytomy" "not fully bifurcating" run -i "$DATA" -it tree_poly.txt -o x "${short[@]}"
sed 's/2.558516/abc/' "$TREE" > tree_badbl.txt
bad "non-numeric branch length" "not a number" run -i "$DATA" -it tree_badbl.txt -o x "${short[@]}"
bad "missing tree file" "Could not open" run -i "$DATA" -it no_such_tree.txt -o x "${short[@]}"

# ---- taxon names that do not match ------------------------------------------------------------------------------
awk -F, -v OFS=, 'NR > 1 {gsub("_", " ", $1)} {print}' "$DATA" > data_spaces.csv
bad "names with spaces, tree with underscores" "spaces and underscores" run -i data_spaces.csv -it "$TREE" -o x "${short[@]}"
sed 's/^Pan_paniscus/Pan_paniscu/' "$DATA" > data_misspelt.csv
bad "data taxon missing from the tree" "Pan_paniscu" run -i data_misspelt.csv -it "$TREE" -o x "${short[@]}"

# ---- data cells ---------------------------------------------------------------------------------------------------
sed '3s/,[^,]*$/,/' "$DATA" > data_blank_last.csv
ok "blank last cell is missing data" run -i data_blank_last.csv -it "$TREE" -o x "${short[@]}"
sed '3s/15.61065197/abc/' "$DATA" > data_abc.csv
bad "text in a numeric cell" "abc" run -i data_abc.csv -it "$TREE" -o x "${short[@]}"
sed '3s/15.61065197/15.6mm/' "$DATA" > data_unit.csv
bad "number with units" "15.6mm" run -i data_unit.csv -it "$TREE" -o x "${short[@]}"
sed 1d "$DATA" > data_noheader.csv
bad "no header row" "header" run -i data_noheader.csv -it "$TREE" -o x "${short[@]}"
sed '3s/,[^,]*$//' "$DATA" > data_ragged.csv
bad "row with too few cells" "line 3" run -i data_ragged.csv -it "$TREE" -o x "${short[@]}"
tr ',' ';' < "$DATA" > data_semicolon.csv
bad "semicolon-separated file" "semicolon" run -i data_semicolon.csv -it "$TREE" -o x "${short[@]}"
bad "missing data file" "Could not open" run -i no_such_data.csv -it "$TREE" -o x "${short[@]}"
awk -F, -v OFS=, '$1 == "Pongo_abelii" {$2 = "NA"} {print}' "$DATA" > data_unobserved.csv
bad "trait never observed in a taxon" "Pongo_abelii" run -i data_unobserved.csv -it "$TREE" -o x "${short[@]}"
awk -F, -v OFS=, 'NR == 3 {for (i = 2; i <= NF; i++) $i = "NA"} {print}' "$DATA" > data_emptyrow.csv
bad "specimen with no values" "line 3" run -i data_emptyrow.csv -it "$TREE" -o x "${short[@]}"
{ cat "$DATA"; printf '\nSolo_taxon,NA,1,2,3,4,5,6,7\n'; } > data_single.csv
sed 's/(Pongo_abelii:3.825854,Pongo_pygmaeus:3.825854)/((Pongo_abelii:1,Solo_taxon:1):2.825854,Pongo_pygmaeus:3.825854)/' "$TREE" > tree_single.txt
bad "single specimen with a missing value" "Solo_taxon" run -i data_single.csv -it tree_single.txt -o x "${short[@]}"
sed '3s/15.61065197/-1/' "$DATA" > data_negative.csv
bad "log transform of a negative value" "positive" run -i data_negative.csv -it "$TREE" -o x "${short[@]}" -log T

# ---- command line ---------------------------------------------------------------------------------------------------
bad "unknown flag" "-zzz" run -i "$DATA" -it "$TREE" -o x -zzz
bad "chain length too large" "-n" run -i "$DATA" -it "$TREE" -o x -n 3000000000 -p 1000 -s 10
bad "chain length in scientific notation" "whole number" run -i "$DATA" -it "$TREE" -o x -n 1e6 -p 1000 -s 10

echo
echo "$pass checks passed, $failed failed"
[ "$failed" -eq 0 ]
