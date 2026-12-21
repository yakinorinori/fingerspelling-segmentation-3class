#!/bin/bash
# 外出先の iPhone から評価ツールを使う
#   評価ツール（パスワード付き）と Cloudflare Tunnel を起動し、iPhone で開く URL を出す。
#   Mac がスリープしないようにする（このウィンドウを閉じるか Ctrl+C で止まる）
#   はじめに一度だけ：brew install cloudflared ／ python app.py --password
cd "$(dirname "$0")"
PY="${PYTHON:-python}"
if ! command -v cloudflared >/dev/null 2>&1; then
  echo "cloudflared がありません：brew install cloudflared"; exit 1
fi
"$PY" app.py --require-password &
APP=$!
sleep 3
if ! kill -0 $APP 2>/dev/null; then echo "評価ツールが起動できませんでした（上のメッセージを見てください）"; exit 1; fi
trap 'kill $APP $TUN 2>/dev/null; exit' INT TERM EXIT
caffeinate -dimsu -w $APP &                      # 評価ツールが動いている間はスリープしない
mkdir -p results
while kill -0 $APP 2>/dev/null; do               # トンネルが切れたら張り直す（そのたびに URL が変わる）
  : > results/tunnel.log
  cloudflared tunnel --no-autoupdate --url http://localhost:5010 >> results/tunnel.log 2>&1 &
  TUN=$!
  for i in $(seq 1 30); do
    URL=$(grep -o 'https://[a-z0-9-]*\.trycloudflare\.com' results/tunnel.log | tail -1)
    [ -n "$URL" ] && break
    sleep 1
  done
  echo "$URL" > results/remote_url.txt
  echo ""
  echo "  iPhone で開く URL： $URL"
  echo "  （results/remote_url.txt にも保存。トンネルを張り直すと URL が変わります）"
  echo ""
  wait $TUN
  echo "トンネルが切れたので張り直します"
  sleep 5
done
