#!/bin/bash

MODEL_NAME="llama3.1"

echo "Starting Ollama server..."
ollama serve &

echo "Waiting for Ollama server to be active..."
while [ "$(ollama list | grep 'NAME')" == "" ]; do
  sleep 1
done

# Check if the model is already available
if ollama list | grep -q "$MODEL_NAME"; then
  echo "Model $MODEL_NAME is already available."
  echo "Running the model..."
  ollama run "$MODEL_NAME"
else
  echo "Model $MODEL_NAME is not available."
  echo "Please download the model through the web UI."
  # Optionally: You can add any further instructions here or just exit
fi