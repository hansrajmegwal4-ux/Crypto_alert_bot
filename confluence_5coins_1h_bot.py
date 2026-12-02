name: 1H 5-Point Confluence Bot (5 Coins)

on:
  schedule:
    - cron: "5 * * * *"   # हर घंटे के 5वें मिनट पर (UTC)
  workflow_dispatch:       # मैन्युअल रन करने के लिए

permissions:
  contents: write

jobs:
  run-confluence-5coins:
    runs-on: ubuntu-latest

    steps:
      - name: Checkout repository
        uses: actions/checkout@v4

      - name: Set up Python
        uses: actions/setup-python@v5
        with:
          python-version: "3.11"

      - name: Install dependencies
        run: pip install -r requirements.txt

      - name: Run 5-Coins 1H Confluence Bot
        env:
          TELEGRAM_BOT_TOKEN: ${{ secrets.TELEGRAM_BOT_TOKEN }}
          TELEGRAM_CHAT_ID: ${{ secrets.TELEGRAM_CHAT_ID }}
        run: python confluence_5coins_1h_bot.py

      - name: Save paper trade state & CSV log
        run: |
          git config --local user.email "action@github.com"
          git config --local user.name "GitHub Action"
          git add -A
          git diff --staged --quiet || git commit -m "Update 5-coins 1H confluence paper trades"
          git push
