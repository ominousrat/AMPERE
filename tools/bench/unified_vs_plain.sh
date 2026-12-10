#!/usr/bin/env bash
# AMPERE unified mode vs plain llama.cpp (same pin, no patches), same model and flags, with and without MTP.
#
#   tools/bench/unified_vs_plain.sh [model.gguf]        env: ROUNDS=3 REPS=2 N=256 TEMP=0.7 BACKEND=vulkan EXTRA="--pp"
#
# Each round runs the 4 arms (ampere/plain x mtp/no-mtp), alternating the engine order between rounds so drift
# (temperature, power limits, page cache) does not favour one side. Every arm is a fresh server load with the planner's
# flags; the plain arm gets the same flags and no AMPERE env vars. Results: bench/ab.jsonl, labels "uvp-<stamp>-...",
# summarized at the end (mean of per-round means, and each round, so the spread is visible).
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")/../.."
ROUNDS=${ROUNDS:-3}; REPS=${REPS:-2}; N=${N:-256}; TEMP=${TEMP:-0.7}; BACKEND=${BACKEND:-vulkan}
model=${1:-${AMPERE_MODEL:-}}
stamp=uvp-$(date +%Y%m%d-%H%M%S)
args=(--backend "$BACKEND" --reps "$REPS" --n "$N" --temp "$TEMP" ${EXTRA:-})
[ -n "$model" ] && args+=(--model "$model")

python3 -c "
from ampere.hw.detect import detect; h = detect(); print('gpu:', h.gpu_name)
import sys; sys.exit(0 if h.unified else 'not an APU (unified mode off): this comparison is for Strix Halo-class machines')"
./ampere.sh build "$BACKEND"; ./ampere.sh build "$BACKEND-plain"

for r in $(seq 1 "$ROUNDS"); do
    if [ $((r % 2)) = 1 ]; then engines=(ampere plain); else engines=(plain ampere); fi
    for mtp in mtp nomtp; do
        for e in "${engines[@]}"; do
            extra=(); [ "$e" = plain ] && extra+=(--plain); [ "$mtp" = nomtp ] && extra+=(--no-mtp)
            echo "== round $r  $e  $mtp"
            python3 -m ampere.bench.ab "${args[@]}" "${extra[@]}" --label "$stamp-$e-$mtp-r$r" || echo "   (failed, see bench/ab-server.log)"
        done
    done
done

python3 - "$stamp" <<'EOF'
import json, statistics, sys
stamp = sys.argv[1]; rows = {}
for l in open("bench/ab.jsonl"):
    r = json.loads(l)
    if not r.get("label", "").startswith(stamp + "-"): continue
    e, m, _ = r["label"][len(stamp) + 1:].split("-")
    rows.setdefault((m, e), []).append(r)
print(f"\n{stamp}  (t/s = mean over prompts and reps; last = last rep only)")
print(f"{'arm':16s} {'tg mean':>8s} {'last':>7s} {'accept':>7s} {'pp':>14s} {'GTT peak':>9s} {'avail min':>9s}  per round / md5")
for m in ("mtp", "nomtp"):
    base = None
    for e in ("plain", "ampere"):
        rs = [r for r in rows.get((m, e), []) if "tg_ts" in r]
        if not rs: print(f"{e + ' ' + m:16s} no successful run"); continue
        tg = statistics.mean(r["tg_ts"] for r in rs); last = statistics.mean(r["tg_last"] for r in rs)
        acc = [r["accept"] for r in rs if r.get("accept")]; pp = [p[1] for r in rs for p in r.get("pp", [])]
        rel = f" ({100 * (tg / base - 1):+.1f}% vs plain)" if base else ""
        if e == "plain": base = tg
        print(f"{e + ' ' + m:16s} {tg:8.2f} {last:7.2f} {statistics.mean(acc) if acc else 0:7.3f} "
              f"{(f'{statistics.mean(pp):.0f}' if pp else '-'):>14s} {max(r['gtt_peak_gib'] for r in rs):9.2f} "
              f"{min((r.get('mem_avail_min_gib') or 0) for r in rs):9.2f}  {[r['tg_ts'] for r in rs]} {sorted({r.get('md5') for r in rs})}{rel}")
EOF
