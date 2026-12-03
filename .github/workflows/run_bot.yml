name: Run 1H 5-Point Confluence Bot

on:
  schedule:
    - cron: "5 * * * *"
  workflow_dispatch:

permissions:
  contents: write

jobs:
  run-confluence-bot:
    runs-on: ubuntu-latest

    steps:
      - name: Checkout repository
        uses: actions/checkout@v4

      - name: Set up Python
        uses: actions/setup-python@v5
        with:
          python-version: "3.11"

      - name: Install dependencies
        run: |
          python -m pip install --upgrade pip
          pip install ccxt matplotlib numpy pandas requests

      - name: Run 1H 5/5 Confluence Bot
        env:
          TELEGRAM_BOT_TOKEN: ${{ secrets.TELEGRAM_BOT_TOKEN }}
          TELEGRAM_CHAT_ID: ${{ secrets.TELEGRAM_CHAT_ID }}
        run: |
          python confluence_20coins_1h_bot.py

      - name: Save state and paper trade logs
        run: |
          git config user.name "github-actions[bot]"
          git config user.email "github-actions[bot]@users.noreply.github.com"
          git add alerts_1h_5of5_state.json paper_trades_1h_5of5.json paper_trades_1h_5of5_log.csv || true
          git diff --staged --quiet || git commit -m "Update 1h 5/5 confluence state & paper trade logs [skip ci]"
          git push || true
