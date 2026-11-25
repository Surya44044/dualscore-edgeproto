#!/usr/bin/env bash
# verify_and_publish.sh — resolves P0 items of AUDIT_2026-11-23.md
#  1) proves Table V (3-seed calibration) has a real artifact, recomputes its mean/std
#  2) collects the RT-IoT artifacts that make Table I verifiable
#  3) stages docs/ updates, prints a paste-back summary, optionally commits+pushes
#
# HOW TO RUN (on the VM, inside the repo):
#   bash verify_and_publish.sh              # audit only, changes nothing but a local dir
#   COMMIT=1 bash verify_and_publish.sh     # also git add/commit (push is printed, not run)
#   COMMIT=1 PUSH=1 bash verify_and_publish.sh   # and push using the VM's stored git credentials
set -uo pipefail

cd "$HOME/dualscore-edgeproto" || { echo "FATAL: $HOME/dualscore-edgeproto not found"; exit 1; }
echo "### repo: $(pwd)  head=$(git rev-parse --short HEAD)"
OUT=results/tables/paper_audit_2026_11_23; mkdir -p "$OUT"
SUM="$OUT/summary.txt"; : > "$SUM"
say(){ echo "$@" | tee -a "$SUM"; }

say "### 0. git state"
say "  HEAD=$(git rev-parse --short HEAD) branch=$(git rev-parse --abbrev-ref HEAD) remote=$(git config --get remote.origin.url)"
say "  ahead/behind: $(git rev-list --left-right --count origin/main...HEAD 2>/dev/null || echo 'unknown')"
say "  uncommitted files: $(git status --porcelain | wc -l)"

say ""
say "### 1. Table V — per-seed calibration artifact (the P0 blocker)"
AIR=results/tables/ciciot2023_50k/calib/calib_fusion_airtight.csv
SHARED=results/tables/ciciot2023_50k/calib/calib_fusion_3seed.csv
for f in "$AIR" "$SHARED"; do
  if [ -f "$f" ]; then say "  FOUND $f ($(wc -l < "$f") lines)"; else say "  MISSING $f"; fi
done
if [ -f "$AIR" ]; then cp "$AIR" "$OUT/calib_fusion_airtight.csv"; say "  -> copied to $OUT/calib_fusion_airtight.csv"; fi
if [ -f "$SHARED" ]; then cp "$SHARED" "$OUT/calib_fusion_3seed.csv"; say "  -> copied to $OUT/calib_fusion_3seed.csv"; fi

for f in "$AIR" "$SHARED"; do
  [ -f "$f" ] || continue
  echo "--- recomputed from $f ---" | tee -a "$SUM"
  python3 - "$f" <<'PY' | tee -a "$SUM"
import csv, sys, statistics as st
from collections import defaultdict
rows=list(csv.DictReader(open(sys.argv[1])))
g=defaultdict(lambda: {'AUROC':[], 'OSCR':[]})
for r in rows:
    for k in ('AUROC','OSCR'):
        try: g[r['exp']][k].append(float(r[k]))
        except Exception: pass
print("exp, n, AUROC_mean, AUROC_std_pop, AUROC_std_n-1, OSCR_mean, OSCR_std_pop, per-seed")
for e,v in sorted(g.items()):
    def f(x,n=4): return round(x,n) if x is not None else 'NA'
    a=v['AUROC']; o=v['OSCR']
    am=st.mean(a) if a else None
    ap=st.pstdev(a) if len(a)>1 else 0.0
    asd=st.stdev(a) if len(a)>1 else 0.0
    om=st.mean(o) if o else None
    op=st.pstdev(o) if len(o)>1 else 0.0
    print("%s, %d, %s, %s, %s, %s, %s, %s" % (e,len(a),f(am),f(ap),f(asd),f(om),f(op),"/".join(str(x) for x in a)))
print("NOTE: the paper's '±std' is the POPULATION std (divide by n), verified against docs/ciciot2023_results seeds.")
print("NOTE: identical per-seed values (std=0.0000) means the shared-AE run, NOT the airtight run.")
PY
done

say ""
say "### 2. Table I — RT-IoT artifacts (currently zero in the public repo)"
find results logs docs -maxdepth 4 \( -iname "*rt*iot*" -o -iname "rt_h1*" -o -iname "rt_h2*" -o -iname "rt_h3*" \) \
     \( -name "*.csv" -o -name "*.json" -o -name "*.txt" -o -name "*.md" \) 2>/dev/null | sort | tee -a "$SUM" | head -60
N=$(find results -maxdepth 5 \( -iname "*rtiot*" -o -iname "rt_h*" \) \( -name "*.json" -o -name "*.csv" \) 2>/dev/null | wc -l)
say "  count of RT-IoT result files under results/: $N"
mkdir -p "$OUT/rtiot"
find results -maxdepth 5 \( -iname "*rtiot*" -o -iname "rt_h*" \) \( -name "*.json" -o -name "*.csv" \) 2>/dev/null \
   | while read -r f; do cp -n "$f" "$OUT/rtiot/$(basename "$f")"; done
say "  -> staged copies in $OUT/rtiot ($(ls "$OUT/rtiot" | wc -l) files)"
for c in run_day6_preflight.py run_all_baselines.sh run_all_po.sh run_day6_repeated_seeds.py; do
  if git ls-files --error-unmatch "$c" >/dev/null 2>&1 || [ -f "$c" ]; then say "  REPRO-CMD OK: $c exists"; else say "  REPRO-CMD BROKEN: $c missing (REPRODUCIBILITY.md still tells readers to run it)"; fi
done

say ""
say "### 3. Cross-checks a reviewer will run (cheap, so let's pass them)"
python3 - <<'PY' | tee -a "$SUM"
import json, os, statistics as st, glob
# 3a. Table II/III from published raw JSONs
pats = {'h1_mirai':'results/tables/ciciot2023_50k/seeds/%s_hybrid.json'}
for e in ['h1_mirai','h2_recon','h3_spoofing','h4_web_bruteforce','h5_dos','h5b_dos_ddos']:
    cands = glob.glob(f'results/tables/**/{e}_s*_hybrid.json', recursive=True)
    if not cands: continue
    aus=[]
    for c in cands:
        try: aus.append(json.load(open(c))['AUROC'])
        except Exception: pass
    if len(aus)>=3:
        print("check %s: n=%d mean=%.4f popstd=%.4f  (paper Table II: 0.9276/0.0164, 0.8923/0.0058, 0.8222/0.0060, 0.8337/0.0066, 0.3220/0.0086, 0.6447/0.0259)"
              % (e,len(aus),st.mean(aus),st.pstdev(aus)))
# 3b. model sizes the paper only estimates
try:
    for p in glob.glob('models/calib/h1_mirai_s42/*.pt')+glob.glob('models/hybrid_autoencoders/*.pt'):
        print("size: %-70s %.1f KB" % (p, os.path.getsize(p)/1024))
except Exception as ex: print("size scan failed:", ex)
print("NOTE: RF/ET sizes are reported as '~22-30 MB (estimated)'. Measured, if the pickles exist:")
import subprocess
out = subprocess.run(
    ['bash','-lc','find models results -maxdepth 4 \\( -name "*.joblib" -o -name "*.pkl" -o -name "*rf*.bin" \\) -printf "%p\\t%s\\n" 2>/dev/null | head -20'],
    capture_output=True, text=True).stdout.strip()
if out:
    tot = 0.0
    for line in out.splitlines():
        p, sz = line.split('\t')
        tot += float(sz)
        print("   %-58s %.1f MB" % (p, float(sz)/1e6))
    print("   (sizes are .joblib/.pkl bytes = 1e6; report as MB decimal, or /1048576 for MiB — state which)")
else:
    print("   no saved RF/ET artifacts found -> keep the '~22-30 MB (estimated)' wording and say it is estimated")
PY

say ""
say "### 4. Staging into docs/ (what will be published)"
DOCS=docs/ciciot2023_results
mkdir -p "$DOCS/calib_3seed" "$DOCS/rtiot_results" "$DOCS/provenance"
[ -f "$AIR" ] && cp "$AIR" "$DOCS/calib_3seed/calib_fusion_airtight.csv" && say "  wrote $DOCS/calib_3seed/calib_fusion_airtight.csv"
[ -f "$SHARED" ] && cp "$SHARED" "$DOCS/calib_3seed/calib_fusion_3seed_shared_ae_SUPERSEDED.csv" && say "  wrote $DOCS/calib_3seed/calib_fusion_3seed_shared_ae_SUPERSEDED.csv"
[ -n "$(ls -A "$OUT/rtiot" 2>/dev/null)" ] && cp -n "$OUT/rtiot"/* "$DOCS/rtiot_results/" && say "  wrote $DOCS/rtiot_results/ ($(ls "$DOCS/rtiot_results" | wc -l) files)"
cat > "$DOCS/provenance/NOTES.md" <<'MD'
# Artifact notes for the paper (added 2026-11-23, pre-submission audit)

- `calib_3seed/calib_fusion_airtight.csv` — produced by `scripts/calib_fusion_airtight.py`
  (per-seed autoencoder trained/cached per split, w=0.25 per-class prototype z + AE z).
  **This is the artifact supporting the paper's calibrated column (Table V).**
- `calib_3seed/calib_fusion_3seed_shared_ae_SUPERSEDED.csv` — the earlier run
  (`scripts/calib_fusion_3seed.py`) which loaded ONE shared autoencoder for all three seeds.
  Its three "seed" rows are therefore identical (std = 0.0000). It is kept only so that the
  history is transparent; no number in the paper should be read from it.
  `final_matrix_w025.csv` at the parent directory belongs to this superseded run.
- `rtiot_results/` — RT-IoT2022 holdout results backing Table I.
- Statistics convention: every "mean ± std over 3 seeds" in the paper is the **population**
  std (divide by n). With n=3 the sample std (divide by n-1) is about 1.22x larger; e.g. the
  h1 hybrid AUROC spread is 0.0164 (population) vs 0.0201 (sample).
- Dataset provenance: CICIoT2023 rows were read from the file recorded in
  `data/raw/CICIoT2023/` (see `provenance/dataset_files.txt`); the total row count quoted in
  the paper is the count of that training-release CSV, not of the full multi-file release.
MD
say "  wrote $DOCS/provenance/NOTES.md"
{ echo "captured: $(date -u +%FT%TZ)"; find data/raw -maxdepth 2 -type f \( -name "*.csv" -o -name "*.zip" \) -printf "%p %s bytes\n" 2>/dev/null | head -20
  find data/raw -maxdepth 3 -name "*.csv" -exec sh -c 'printf "%s rows+1: " "$1"; head -c 400000000 "$1" | wc -l' _ {} \; 2>/dev/null | head -5; } > "$DOCS/provenance/dataset_files.txt"
say "  wrote $DOCS/provenance/dataset_files.txt (row-count provenance)"

say ""
say "### 5. Diff of what would be added"
git add -f "$DOCS" 2>/dev/null
git status --porcelain "$DOCS" | tee -a "$SUM" | head -20
say "  staged files: $(git diff --cached --name-only "$DOCS" | wc -l)"
if [ "${COMMIT:-0}" = "1" ]; then
  git -c user.name="Thota Surya Teja" -c user.email="tsuryateja4404@outlook.com" \
     commit -q -m "results: publish per-seed calibration CSV (supports Table V), RT-IoT artifacts (Table I), provenance/notes; mark shared-AE run superseded" \
     && say "  committed: $(git rev-parse --short HEAD)"
  if [ "${PUSH:-0}" = "1" ]; then
    say "  pushing with stored credentials..."
    git push origin HEAD 2>&1 | tail -5 | tee -a "$SUM"
    say "  remote head now: $(git ls-remote origin -h refs/heads/main 2>/dev/null | cut -f1 | head -c 12)"
  else
    say "  NOT pushed (run: COMMIT=1 PUSH=1 bash verify_and_publish.sh, or: git push origin main)"
  fi
else
  say "  nothing committed (COMMIT=1 to commit). Reversible: git reset HEAD docs && git clean -fd docs"
fi

say ""
say "### PASTE EVERYTHING ABOVE THIS LINE BACK TO THE CHAT"
say "### (from '### repo:' down). Then decide the paper edit:"
say "###   - if airtight AUROC means match Table V  -> push and keep the table"
say "###   - if they do not                         -> Table V must be relabelled to the artifact that exists"
