# meetingTracker

A local desktop app for recording one-on-one meetings between a lab head and lab
members, transcribing them, and producing a structured summary that is emailed to
both people.

Audio is recorded and transcribed on your own machine (Whisper via
[faster-whisper](https://github.com/SYSTRAN/faster-whisper), speaker separation via
[pyannote](https://github.com/pyannote/pyannote-audio)). Only the finished text
transcript is sent to the [Anthropic API](https://docs.anthropic.com/) to write the
summary, and that step is optional.

## What it does

- **1:1 meetings.** Pick a trainee, check the mic, record. At the end, the app
  diarizes and transcribes the audio, asks Claude for a summary (overview, action
  items, decisions, discussion, an AI analysis), and emails it. Action items carry
  forward to the next meeting with that person and can be ticked off in between.
- **One-off meetings.** The same pipeline for meetings that are not a trainee 1:1
  (collaborators, committees, visitors), with attendee emails, optional context
  documents (PDF, .docx, text) for Claude to read, and an option to skip the summary
  and keep only the transcript.
- **Process an audio file.** Run an existing recording (WAV, or a Zoom `.m4a`)
  through the pipeline, with or without a summary.
- **Questions to Claude.** Say "Hello Claude, ... Thank you Claude" during a meeting
  and the question is answered in the summary.
- **Weekly outlook.** A digest across all trainees' latest summaries for the lab
  head: their own action items, collaboration opportunities, and longer-term support
  needs. Run from the app or on a schedule (`python weekly_outlook.py`).
- **Guards against forgotten recordings.** "End & Trim" offers cut points at long
  silences, and after 3 hours the app warns, then stops itself unless told to keep
  going.
- **Lab knowledge.** After each 1:1, a second Claude call extracts durable facts about how the
  lab works (equipment, protocols, who to ask) into `lab_knowledge/`.

Processing runs in a background queue, so you can start the next meeting while the
previous one is still being transcribed.

## Requirements

- Python 3.10 or newer.
- A CUDA GPU is recommended. It runs CPU-only too: on an Apple Silicon laptop,
  diarization uses MPS and a 60-minute meeting transcribes in about 25 minutes.
- An [Anthropic API key](https://console.anthropic.com/). The app currently asks for
  one at startup even if you only plan to make transcripts.
- A [Hugging Face token](https://huggingface.co/settings/tokens), with the user
  conditions accepted for
  [pyannote/speaker-diarization-3.1](https://huggingface.co/pyannote/speaker-diarization-3.1)
  and [pyannote/segmentation-3.0](https://huggingface.co/pyannote/segmentation-3.0).
- For email: an SMTP account. With Gmail, use an
  [App Password](https://myaccount.google.com/apppasswords).

## Setup

```
conda create -n meetingTracker python=3.11
conda activate meetingTracker
# Install PyTorch for your platform first: https://pytorch.org/get-started/locally/
pip install -r requirements.txt
```

Copy `config.example.json` to `config.json` and fill in at least
`anthropic_api_key`, `huggingface_token`, `supervisor_email` and `smtp_username`.
`config.json` is git-ignored. Store the SMTP password in your system keychain rather
than in the file:

```
python -c "import keyring; keyring.set_password('meetingTracker_smtp', 'you@gmail.com', 'APP_PASSWORD')"
```

On a machine without CUDA, set `whisper_device` to `"cpu"` and
`whisper_compute_type` to `"int8"`. Settings that differ per machine can go in an
overlay file named `config.<sys.platform>.json` (for example `config.darwin.json` on
a Mac), which is merged over `config.json`.

## Run

```
python main.py
```

`launch.bat` (Windows) and `launch_mac.command` (macOS) are double-click launchers;
edit the environment path in them to match your install.

Add trainees from the trainee list screen. Each gets a folder under `trainees/`
holding a `profile.md` (put `- **Email**: name@example.edu` under
`## Personal Information` so summaries are emailed to them), optional `notes.md`,
and their meeting summaries.

## Privacy

Recordings, transcripts and summaries stay on your machine, except that the
transcript text goes to the Anthropic API when a summary is requested and the
summary is sent by email. Audio recorded by the app is deleted after a successful run
(imported files are never touched), and transcripts
are deleted unless you choose to keep them. Make sure everyone in the meeting knows
it is being recorded.

## Tests

```
pytest tests -q
```

## Developer notes

`CLAUDE.md` is the detailed design document: module map, configuration keys, the
GPU and CPU resource caps that keep the desktop responsive while processing, and the
reasoning behind the prompts.

## License

MIT. See [LICENSE](LICENSE).
