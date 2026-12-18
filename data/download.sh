#!/usr/bin/env bash
# UCI Machine Learning Repository, dataset 296, CC BY 4.0
set -euo pipefail
cd "$(dirname "$0")"
curl -sL -o uci.zip "https://archive.ics.uci.edu/static/public/296/diabetes+130-us+hospitals+for+years+1999-2008.zip"
unzip -o -q uci.zip && rm uci.zip
echo "data/diabetic_data.csv ready"
