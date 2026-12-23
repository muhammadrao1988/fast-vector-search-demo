#!/bin/sh
# One command to run the whole demo: start the database, run, stop the database.
# Usage:  ./run.sh            (or:  ./run.sh --no-llm  where the demo supports it)
cd "$(dirname "$0")" || exit 1

if ! docker info >/dev/null 2>&1; then
  echo "Starting Docker ..."
  open -a Docker 2>/dev/null
  tries=0
  until docker info >/dev/null 2>&1; do
    tries=$((tries + 1))
    if [ "$tries" -gt 60 ]; then echo "Docker did not start. Open the Docker app and try again."; exit 1; fi
    sleep 2
  done
fi

echo "Starting the database ..."
docker compose up -d --build --wait >/dev/null 2>&1 || { echo "The database did not start."; exit 1; }

python3 demo.py "$@"
result=$?

echo
echo "Stopping the database ..."
docker compose down -v >/dev/null 2>&1
exit $result
