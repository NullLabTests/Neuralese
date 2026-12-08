#!/usr/bin/env bash
# Example 3: create a demo checkpoint and drive the CLI end to end.
#
# Requires the package to be installed (`pip install -e .`).
# Run from anywhere:
#   bash examples/03_checkpoint_cli.sh
set -euo pipefail

cd "$(dirname "$0")/.."

NEURALESE="${NEURALESE:-}"
if [[ -n "$NEURALESE" ]]; then
  read -r -a CLI <<< "$NEURALESE"
elif command -v neuralese >/dev/null 2>&1; then
  CLI=(neuralese)
else
  # Fallback for a source checkout without the venv on PATH.
  CLI=(python -m neuralese.cli)
fi
CHECKPOINT="${TMPDIR:-/tmp}/neuralese_example_checkpoint.pt"

echo "== create an untrained demo checkpoint =="
"${CLI[@]}" checkpoint --output "$CHECKPOINT" --tokenizer bytes

echo
echo "== encode through the checkpoint =="
"${CLI[@]}" encode "Neuralese externalizes the residual stream." \
  --checkpoint "$CHECKPOINT" --flat

echo
echo "== inspect a code tuple =="
"${CLI[@]}" inspect --codes 40,9,7,4 --checkpoint "$CHECKPOINT"

echo
echo "== reconstruct a latent =="
"${CLI[@]}" reconstruct --text "Decode these codes back into a vector." \
  --checkpoint "$CHECKPOINT" --output "${TMPDIR:-/tmp}/neuralese_latent.pt"

echo
echo "== fidelity =="
"${CLI[@]}" fidelity --text "How much latent information survives RVQ?" \
  --checkpoint "$CHECKPOINT"

echo
echo "Demo checkpoint: $CHECKPOINT"
echo "This checkpoint is untrained; codes are real RVQ outputs without learned semantics."
