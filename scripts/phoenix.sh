#!/bin/zsh
# Local Arize Phoenix on 127.0.0.1:6006. Traces are stored in ~/.phoenix (never leaves the Mac).
# Runs from an isolated uv tool environment so the project venv stays small.
export PHOENIX_HOST=127.0.0.1
export PHOENIX_PORT=6006
export PHOENIX_TELEMETRY_ENABLED=false
# graphql-core 3.3 breaks strawberry's imports in Phoenix's server; pin it.
exec uvx --from 'arize-phoenix>=12,<15' --with 'graphql-core<3.3' phoenix serve
