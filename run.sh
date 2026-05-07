#!/bin/bash
set -e
cd "$(dirname "$0")"

VENV=".venv"

if [ ! -d "$VENV" ]; then
    echo "Creating virtual environment..."
    /usr/bin/python3 -m venv "$VENV"
    echo "Installing dependencies..."
    "$VENV/bin/pip" install --upgrade pip -q
    "$VENV/bin/pip" install -r requirements.txt
    echo "Setup complete."
fi

exec "$VENV/bin/python" main.py
