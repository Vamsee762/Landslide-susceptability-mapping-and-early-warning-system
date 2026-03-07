#!/bin/bash

set -e

echo "Killing existing servers..."
fuser -k 8000/tcp || true
fuser -k 5500/tcp || true

echo "Starting backend..."
cd "backend"
uvicorn app:app --reload &

sleep 2

echo "Starting frontend..."
cd "../frontend"
python3 -m http.server 5500 &

sleep 1

echo "Opening browser..."
xdg-open "http://127.0.0.1:5500/index.html"
#chmod +x run.sh 
#./run.sh