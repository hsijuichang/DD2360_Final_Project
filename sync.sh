#!/bin/bash
set -e
cd "$(dirname "$0")"          # 先切到 sync.sh 所在的資料夾（repo 根目錄）
rsync -az --exclude .git --exclude build --exclude .DS_Store ./ colab:/content/llm.c/
ssh colab "cd /content/llm.c/dev/cuda && $*"