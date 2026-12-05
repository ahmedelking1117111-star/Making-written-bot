# Essay PDF Bot

Turns a lecture PDF (with your highlights and notes) into an
English-only essay-questions PDF, with a mnemonics slide at the end.

## Setup
pip install -r requirements.txt

## Run (command line)
python essay_pdf_bot.py lecture.pdf

## Run (Telegram bot)
python essay_pdf_bot.py --bot

## Environment variables
- GEMINI_API_KEY: your Gemini API key
- TELEGRAM_TOKEN: your Telegram bot token (bot mode only)
