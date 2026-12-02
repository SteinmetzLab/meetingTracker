#!/bin/zsh
# Double-click in Finder to start meetingTracker on the Mac (Miniforge env).
# Terminal stays open so errors are visible; the first run asks for microphone access.
cd "$(dirname "$0")"
source ~/miniforge3/bin/activate meetingTracker
python main.py
