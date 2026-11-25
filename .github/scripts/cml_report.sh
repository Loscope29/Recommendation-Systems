#!/usr/bin/env bash
# Construit report.md à partir des sorties du pipeline et le publie en commentaire de PR.
set -euo pipefail

FENCE='```'
{
  echo "# Rapport d'entraînement — système de recommandation"
  echo
  echo "Commit ${GITHUB_SHA} · données **${DATA_SOURCE:-inconnues}**"
  if [ "${DATA_SOURCE:-}" = "synthetiques" ]; then
    echo
    echo "> ⚠️ Jeu synthétique : ces chiffres valident la mécanique du pipeline, pas la performance métier."
  fi
  echo
  if [ -f reports/metrics/train_report.md ]; then
    cat reports/metrics/train_report.md
  else
    echo "Le rapport n'a pas été produit (voir le journal)."
  fi
  echo
  if [ -f reports/metrics/train_test_metrics.png ]; then
    echo "![métriques de test](./reports/metrics/train_test_metrics.png)"
  fi
  echo
  echo "<details><summary>Journal d'entraînement</summary>"
  echo
  echo "${FENCE}text"
  tail -n 40 train.log 2>/dev/null || true
  echo "${FENCE}"
  echo "</details>"
} > report.md

cml comment create report.md
