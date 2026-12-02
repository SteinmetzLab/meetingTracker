# meetingTracker

Local Tkinter app for recording 1:1 meetings between a neuroscience professor and
trainees, transcribing them with Whisper, diarizing with pyannote, and producing
structured Markdown summaries via the Anthropic API.

## Run

```
conda activate meetingTracker
python main.py
```

GPU (CUDA 12.6) is used by both Whisper (`device: cuda`, `compute_type: float16`)
and pyannote. PyTorch is `2.11.0+cu126`.

### On the Mac laptop

The repo is shared with the Windows desktop through Dropbox, so `config.json` keeps
its CUDA settings and Mac-only values live in `config.darwin.json`, merged over it
by `load_config()` (any `config.<sys.platform>.json` works the same way). The Mac
env is Miniforge (native arm64), not the old Rosetta Anaconda one:

```
source ~/miniforge3/bin/activate meetingTracker
python main.py
```

- Whisper runs on the CPU (`int8`; ctranslate2 has no Metal backend). Measured:
  `medium`, 8 threads, beam 5 transcribes speaker segments at ~0.4x real time, so
  a 60-minute meeting takes ~25 minutes. `whisper_beam_size: 1` in the overlay
  roughly halves that at some accuracy cost.
- pyannote runs on MPS (`diarization_device: "mps"`): 10 min of audio in ~16 s,
  versus ~5 min on the CPU, with identical accuracy on a synthetic 3-speaker test
  (`tests/make_synthetic_meeting.py`). If MPS raises, `Diarizer.diarize()` moves
  the pipeline to the CPU and retries, and stays there for the session.
- macOS dark mode: Tk widgets without explicit colors inherit white text, and
  `tk.Button` ignores `bg` under Aqua (a native white button with pale text). Give
  every label/entry in a light dialog explicit `fg`/`bg`, and use
  `widgets.make_link_button()` for buttons on dark headers.
- Quitting (window close or Cmd+Q) asks first if a meeting is recording or jobs are
  still queued (`MeetingTrackerApp._on_close`); the recording only lives in memory
  until End Meeting.
- Worker threads must not call Tk: use `app.call_soon(fn, *args)`, drained on the
  main thread. Direct `after()` from threads works on Windows but can crash macOS Tk.
- The first run needs macOS microphone permission for the terminal app. If it is
  denied, sounddevice records silence without an error: the mic-check meter is how
  you find out.
- SMTP: `keyring` uses the macOS Keychain, which starts empty. Set the Gmail App
  Password once with the `keyring.set_password(...)` line under "config.json"
  below, run from the Miniforge env.

## Weekly outlook

A cross-trainee digest for the professor: gathers each trainee's most recent
summary + profile, sends them to Claude in one query, and produces a concise
outlook (the prof's own action items, cross-trainee collaboration opportunities,
a vision/critical take, long-term support needs). Saved to `outlooks/` and emailed
to `supervisor_email`. Two triggers, both calling `ai.weekly_outlook.run_weekly_outlook`:

- In-app: "Weekly Outlook" button on the trainee list screen (runs in a thread).
- Standalone: `python weekly_outlook.py` — wire to Windows Task Scheduler for the
  automatic Sunday 5pm run. Point the scheduler at the env Python directly with
  "Start in" set to the repo root, e.g.
  `C:\Users\nicks\Anaconda3\envs\meetingTracker\python.exe weekly_outlook.py`.

## Per-meeting flow

1. Mic check → Begin Recording. There is **no live transcription** (see below).
2. End Meeting → full audio captured from `recorder.stop()`.
3. WAV saved to `audio_temp_dir` (outside Dropbox), inside the job.
4. Background thread runs pyannote diarization on the full audio, then re-transcribes
   each speaker segment to produce the diarized transcript (`[Speaker 1]: ...`).
5. Diarized transcript (or the windowed full-audio fallback) → Claude → Markdown
   summary.
6. Claude prepends `<!-- SPEAKER_ASSIGNMENT: Speaker 1=Prof, Speaker 2=Name -->`;
   `pipeline._extract_speaker_assignment()` parses, strips, and uses it to
   rewrite the diarized transcript with real names.
7. Email sent (multipart plain + HTML, optional transcript attachments).
8. Durable lab knowledge extracted to `lab_knowledge/` (second Claude call; see
   below). Best-effort — never fails the meeting.
9. Cleanup: WAV always deleted on success; transcripts deleted unless "Keep
   transcript files" was checked.

Steps 3–9 run in a **background job** (`processing/meeting_job.py`), so step 1 for
the next trainee can begin while a previous meeting is still processing — though the
jobs themselves are **queued and run one at a time**. Steps 4–9 live in
`processing/pipeline.py` (`build_transcript_for_summary` +
`generate_and_deliver_summary`), shared by the live meeting and the
"Process Recording" path so there is only one copy of the pipeline.

## End & Trim (cropping a forgotten recording)

Next to "End Meeting" is a smaller **"End & Trim…"**. It stops the recorder, scans
for long silences, and offers cut points before anything is processed — for when
End Meeting was forgotten and the tail caught whatever was said in the room
afterwards. Everything after the cut is discarded and never transcribed.

Automatic trimming cannot solve this: what gets overheard is other *conversation*,
not silence, so there is no quiet tail to detect. What is reliable is that a meeting
ending leaves a pause before anything else happens — so `audio/trim.py` finds gaps
≥90 s and offers each as a candidate, and the human (who knows roughly how long the
meeting ran) picks. There is also a "keep the first N minutes" box for when no gap is
found. Cancelling leaves the meeting stopped but unprocessed with the buttons
re-enabled, so a mis-click can't discard a recording.

The silence threshold is **relative** — 8% of the 75th percentile of the RMS
envelope — so it works across microphones and gain settings. Verified that a 3-minute
pause is found and that 4 s / 8 s conversational pauses are not offered.

## Auto-stop after 3 hours

A second guard against a forgotten End Meeting. After 3 h of recording
(`MeetingScreen.AUTO_STOP_AFTER_S`) the screen beeps (Windows system sound via
`winsound`, since `bell()` is often silent there; Tk `bell()` elsewhere), turns
the header red, raises the window, and shows a red banner: "Auto-stopping in
M:SS. Click here to keep going and prevent auto-stop." It beeps again every 30 s.
Clicking the banner or "Keep going" restarts the full 3 h. If nobody clicks within
2 min (`AUTO_STOP_GRACE_S`), it stops and opens End & Trim, so the overheard tail
can be cut; cancelling that leaves the recording stopped but unprocessed, as
usual. Elapsed time comes from `time.monotonic()`, polled once a second, not from
one long `after()`. It applies to one-off meetings too (inherited).
Tests: `tests/test_autostop.py` (intervals shortened to fractions of a second).

## Persistent action-item ticks

Carried action items are tickable **between** meetings on the trainee detail screen's
Action Items tab, not just during a meeting. Ticks are written to
`trainees/{Name}/resolved_items.json` on every toggle, so they survive closing the
app and arrive pre-ticked on the meeting screen, whose boxes write back to the same
store. `_finalize()` therefore just reads the boxes — they already reflect both.

- `storage/resolved_items.py` — `ResolvedItemStore`. Keys on the item's ID token
  (`2026-05-12b.3`) when present; older ID-less items fall back to a SHA1 of the
  normalised text, which survives whitespace and `**bold**` churn when Claude copies
  an item forward verbatim.
- `gui/action_items.py` — `build_checklist()`, shared by both screens so they cannot
  render or persist differently.
- `store.prune()` runs whenever a checklist is built, dropping ticks for items that
  are no longer carried forward, so the file doesn't grow without bound.
- A corrupt `resolved_items.json` is logged and treated as empty — it must never
  block a meeting.

## Dates in prompts

Both summary prompts give Claude the meeting's weekday and tell it to keep
deadlines as spoken ("by Friday") unless it is certain of the calendar date. An
audit of the trainee summaries before this found 5 of 8 weekday+date pairs wrong
(e.g. "Tuesday 2026-05-11", a Monday). Same-day suffixes (`2026-05-12b`) are
stripped before the weekday lookup.

## One-off meetings

"One-off Meeting" on the trainee list screen records a meeting that is not a
trainee 1:1 (collaborators, a committee, visitors) through the same record →
diarize → transcribe → Claude → email pipeline. The details dialog
(`ask_oneoff_details()` in `gui/oneoff_meeting_screen.py`) holds: meeting name
(pre-filled `Meeting YYYY-MM-DD HH:MM`), date, attendee names, attendee emails,
number of speakers (blank = pyannote estimates; auto-fills from the attendee count
until typed in), context files, notes for Claude, and "Send transcript" (on).

- The dialog pops up when the screen opens ("Later" dismisses it), is reachable from
  the header and the Meeting Details tab while recording, and is shown again as a
  confirmation at End Meeting / End & Trim. Cancelling that confirmation leaves the
  meeting stopped but unprocessed (`MeetingScreen._return_to_stopped()`), so the
  audio is never lost.
- "…or process an existing recording instead" on the mic-check phase runs an audio
  file through the same one-off pipeline; the file is never deleted.
- **"Process Audio File…"** on the trainee list screen does the same thing without
  opening the one-off screen first (both call `process_audio_file()` in
  `gui/oneoff_meeting_screen.py`).
- **Transcript only:** the details dialog has "Generate a summary with Claude and
  email it" (`OneOffDetails.generate_summary`, default on; old `meeting.json` files
  without the key load as on). Unticked, `meeting_job._run_transcript_only_stage()`
  replaces the summary stage: no API call, no email, speakers stay `Speaker N`, the
  transcript is always kept in the meeting folder, and for an imported file a copy
  goes next to the source audio (never overwriting an existing file there).
- `load_wav()` decodes formats libsndfile can't open (Zoom's `.m4a`/AAC) with PyAV
  via `faster_whisper.decode_audio`. Before this, "process an existing recording"
  listed `*.m4a` in its file picker but failed on every Zoom file.
- `OneOffMeetingScreen` subclasses `MeetingScreen` and overrides its "Hook:" methods;
  the mic check, recording and trim code is shared, not copied.
- Storage: one folder per meeting, `oneoff_meetings/{date}_{HHMM}_{slug}/`, holding
  `meeting.json` (the details as entered), the summary, and transcripts if kept.
  `storage/oneoff.OneOffMeeting` has the same `name` / `*_path(date_str)` interface
  as `Trainee`, which is all `build_transcript_for_summary()` needs.
- Summary: `ONEOFF_SUMMARY_*` prompts in `ai/prompts.py` (sections A Overview,
  B Action Items (by owner), C Decisions, D Discussion, E AI Analysis, F Questions
  to Claude). No previous summary or carry-forward. Written for every attendee,
  some possibly outside the lab. The speaker mapping is **confidence-gated**: Claude
  maps `Speaker N` to an attendee only on clear evidence and leaves the rest
  unmapped, because with several people a wrong attribution in a transcript sent to
  all of them is worse than none. In GUI testing Claude swapped two speakers by
  treating "Thanks, Nick" as evidence the *speaker* was Nick, so there are three
  layers now: the prompt spells out that saying a name means addressing that
  person; the one-off call runs with adaptive thinking (summary takes ~30-60 s);
  and `pipeline.speaker_map_conflicts()` discards the whole mapping if any mapped
  speaker says their own first name outside a self-introduction. After the fix,
  4/4 re-runs on the failing transcript mapped correctly.
- "Past One-offs" on the trainee list opens `gui/oneoff_list_screen.py`: every
  meeting folder newest first, with Summary / Transcript / Details tabs and
  open-file buttons. It rescans when a job finishes.
- Context files (`storage/context_docs.py`): PDFs go to the API natively as
  `document` blocks (Claude sees page images too, so figures and scans survive), up
  to 100 pages and 18 MB total; beyond that, pypdf text extraction with a note.
  `.docx` (python-docx) and text files are inlined as text. `.doc` and slide decks
  are rejected in the dialog (export to PDF). Unreadable files never fail the job;
  a note is appended to the summary instead.
- Email: to the attendee emails plus `supervisor_email` (de-duplicated). A failed or
  skipped send shows on the job row ("EMAIL NOT SENT: …") instead of only in the log.
- No lab-knowledge extraction for one-offs: that prompt assumes a professor/trainee
  1:1. Weekly outlook does not read `oneoff_meetings/`.

## Process an existing recording

"Process Recording…" on the trainee detail screen runs an existing audio file
through the same diarize→summarize→email pipeline — for recordings made outside
the app, or audio rescued by killing the app mid-processing. Pick a file, set the
meeting date / speaker count / keep-transcripts, and it runs in a background thread.
The summary input may also be a spoken *recounting* of a meeting rather than a
verbatim transcript (the summary prompt is primed for both). The user's source
audio is never deleted (`cleanup_audio_path=None`); `load_wav()` decodes and
resamples it to the pipeline's mono 16 kHz.

## File naming

`Trainee.next_meeting_date_str()` picks `2026-05-12`, then `2026-05-12b`, `c`, ...
if any related file for that date already exists. One string is computed in
`_finalize()` and used for the WAV, both transcripts, and the summary — they
always share a suffix. Pass `base=<ISO date>` to anchor on a day other than today
(used by "Process Recording" for meetings recorded earlier).

## Module map

- `main.py` — entry point; sets up logging and launches `MeetingTrackerApp`.
- `gpu_report.py` — standalone per-process VRAM diagnostic (repo root, like
  `weekly_outlook.py`). See "Diagnosing VRAM" below.
- `config.py` — `Config` dataclass + `load_config()`; reads `config.json`.
- `gui/app.py` — root window, screen router, owns the shared `Transcriber` and
  `Diarizer`. Whisper loads at startup; pyannote loads lazily when recording begins
  (`start_loading_diarizer()`).
- `gui/trainee_list_screen.py` / `trainee_detail_screen.py` — trainee selection
  and pre-meeting view (tabs: Brief / Action Items / Last Summary). The detail
  screen also hosts "Process Recording…" (import an existing WAV → same pipeline as
  a job; `_ask_recording_options()` is its dialog).
- `gui/meeting_screen.py` — mic check phase + recording phase (tabs: Action Items /
  Last Summary; no live transcript). Hands off to `processing/meeting_job.py` and
  returns to the trainee list immediately. Holds "End Meeting", "End & Trim…", and
  `_ask_trim_options()`.
- `gui/oneoff_meeting_screen.py` — `OneOffMeetingScreen` (a `MeetingScreen`
  subclass) and the one-off details dialog. See "One-off meetings".
- `storage/oneoff.py` — `OneOffDetails` / `OneOffMeeting`, folder creation, email
  and list parsing.
- `storage/context_docs.py` — context files → Anthropic document blocks / text.
- `tests/` — `pytest tests -q` from the Miniforge env. Includes a Tk smoke test of
  the one-off flow (mic and model loading stubbed) and
  `make_synthetic_meeting.py`, which builds a 3-voice test meeting with `say`.
- `gui/action_items.py` — the carried-item checklist shared by the meeting and
  detail screens; ticks persist via `storage/resolved_items.py`.
- `audio/trim.py` — RMS envelope, long-silence detection, and cropping for
  "End & Trim…". Pure numpy, no torch.
- `storage/resolved_items.py` — per-trainee record of which carried action items
  have been ticked off. See "Persistent action-item ticks".
- `processing/jobs.py` — `Job` + `JobRegistry`: background work that outlives the
  screen that started it. Tk-free; takes a `marshal` callable so all state changes
  land on the main thread.
- `processing/meeting_job.py` — runs a whole post-meeting pipeline as a Job
  (save WAV → diarize → summarize → email → lab knowledge → cleanup). Shared by
  the live meeting and "Process Recording". Owns `_QUEUE` + the single
  `MeetingJobWorker` thread, so jobs run one at a time. `Job.on_retry` re-queues
  only the summary stage.
- `gui/job_panel.py` — the "PROCESSING" strip at the bottom of the root window;
  one compact row per job with a progress bar, Retry/Open/Dismiss.
- `processing/gpu_budget.py` — GPU/CPU budgeting: the shared `GPU_LOCK`, VRAM cap
  and reporting, device planning, thread caps, `low_priority()`, `yield_gpu()`.
  See "Resource caps" below. Imports torch lazily.
- `processing/pipeline.py` — headless post-meeting pipeline shared by the live
  meeting and "Process Recording". `build_transcript_for_summary()` (diarize →
  per-speaker transcribe, with full-audio fallback) and
  `generate_and_deliver_summary()` (summary → relabel → action-item IDs → write →
  email → cleanup). The two stages are split so the summary can be retried without
  re-diarizing. Holds the speaker-assignment / ID-injection helpers.
- `gui/widgets.py` — markdown renderer for `tk.Text` (`render_markdown`),
  styled buttons, status bar.
- `audio/recorder.py` — sounddevice-based chunked recorder.
- `transcription/transcriber.py` — `faster-whisper` wrapper.
- `diarization/diarizer.py` — pyannote 3.1 wrapper; auto-detects CUDA in
  `load_pipeline()`. `diarize(audio, num_speakers=N)` runs segmentation.
  `build_labeled_transcript()` emits generic `Speaker N` labels (Claude resolves).
- `ai/prompts.py` — system + user prompts (per-meeting summary, weekly outlook, and
  lab-knowledge extraction). The summary prompt is intentionally terse-biased; the
  lab-knowledge prompt is deliberately the opposite.
- `ai/lab_knowledge.py` — second, independent Claude call over the same transcript
  that harvests durable facts about how the lab works. See "Durable lab knowledge".
- `ai/summarizer.py` — Anthropic client; `max_tokens=16384`; logs a warning if
  Claude hits `stop_reason=max_tokens`.
- `ai/weekly_outlook.py` — builds the cross-trainee prompt, calls Claude
  (`max_tokens=8192`), archives to `outlooks/`, emails the supervisor.
  `run_weekly_outlook()` is the shared entry; `weekly_outlook.py` (repo root) is the
  Task Scheduler wrapper.
- `notifications/emailer.py` — SMTP. `send_email()` is the generic sender (multipart
  plain+HTML, attachments); `send_summary_email()` wraps it. Reads password from Windows Credential Manager
  via `keyring` (key: `meetingTracker_smtp`, user = smtp_username); falls back to
  `smtp_password` in config. Body sent as multipart plain + HTML (HTML rendered
  from the markdown source with the `markdown` library). Accepts attachments.
- `storage/trainee.py` — `Trainee` dataclass; path builders take a `date_str`;
  `next_meeting_date_str(base=None)` handles per-day dedup; `email()` parses
  `- **Email**:` from `profile.md`.
- `storage/file_io.py` — wav save/`load_wav` (decode + down-mix + resample to
  mono 16 kHz; uses `soundfile` if present, else stdlib `wave`), text I/O,
  markdown section parser (`parse_summary_sections`), `build_pre_meeting_brief`.

## config.json

```
anthropic_api_key, huggingface_token, claude_model
whisper_model_size, whisper_device ("cuda"), whisper_compute_type ("float16")
audio_sample_rate, audio_chunk_seconds (20)
gpu_memory_fraction (0.45)        # ceiling on torch's share of the card
gpu_headroom_gib (1.5)            # VRAM left for the desktop
gpu_min_free_gib (3.0)            # below this, diarize on CPU
gpu_cpu_fallback_when_low (true)  # set false to force GPU regardless
gpu_yield_ms (10)                 # pause between speaker segments
whisper_cpu_threads (6), torch_cpu_threads (6)   # of 16 logical CPUs
whisper_beam_size (5)             # drop to 1 for a faster, slightly worse pass
diarization_batch_size (32)       # pyannote's own default
transcribe_window_seconds (300)   # full-audio fallback window
low_priority_processing (true)
diarization_device ("auto")       # or "cpu" / "mps" / "cuda" to force one
trainees_dir, audio_temp_dir, oneoff_dir ("oneoff_meetings")
lab_knowledge_dir ("lab_knowledge"), lab_knowledge_model ("" = use claude_model)
supervisor_email, smtp_host, smtp_port, smtp_username, smtp_password (leave blank)
```

SMTP password lives in keyring, not config. Set it once with:
```
python -c "import keyring; keyring.set_password('meetingTracker_smtp', 'you@gmail.com', 'APP_PASSWORD')"
```

Gmail requires an App Password (Google Account → Security → 2FA → App passwords).

## Trainee data

`trainees/{Folder_Name}/`:
- `profile.md` — `## Personal Information` includes `- **Email**: ...`
- `notes.md` (optional, freeform between-meeting notes; included in the brief)
- `{date_str}_{Name}_Summary.md`
- `{date_str}_{Name}_Transcript_Live.md` (only if "Keep & send transcript" was on).
  No longer a live transcript: it now holds the plain full-audio transcript
  written when diarization was unavailable. The name is kept for compatibility.
- `{date_str}_{Name}_Transcript_Diarized.md` (same)
- `resolved_items.json` — ticked-off carried action items (see below)

The summary structure (sections A–F) is parsed by `parse_summary_sections()` in
`file_io.py`. Section C carry-forwards come from prior section B via
`build_pre_meeting_brief()`. Section F (Questions Addressed to Claude) is optional —
Claude emits it only when the transcript contains a question bracketed by
"Hello Claude" … "Thank you Claude", and answers it inline. Summaries are sorted
lexicographically reverse-by-name for "latest", so date-suffix order works
correctly (`b` > base).

## Concurrent meetings (queued, processed one at a time)

Post-meeting processing runs as a **background job**, so a meeting can be started
while a previous one is still being processed. Before this, the meeting screen owned
the pipeline thread and reported progress via `self.after()` on its own widget, so it
had to stay alive until the pipeline finished — the workaround was a second copy of
the app, which doubled VRAM.

**Jobs are queued and run strictly serially** (`_QUEUE` + one `MeetingJobWorker`
thread in `meeting_job.py`). Overlapping meetings only ever contended for the same
GPU and the same handful of CPU threads, so running them at once made every meeting
slower without finishing any sooner. Queueing keeps the UI free — the point of the
job system — while giving each meeting the machine to itself. A waiting job shows
"Queued — N meeting(s) ahead".

- "End Meeting" assembles a `MeetingJobSpec`, calls `meeting_job.start()`, and
  returns to the trainee list immediately. Saving the WAV happens inside the job.
- The job panel is packed on the root window with the screens in a separate
  `_screen_host` frame, so it survives `show_screen()` destroying a screen.
- Failures surface as a **Retry button on the job row, not a modal** — a dialog
  stealing focus mid-recording would be worse than the failure itself. Retry
  re-queues only the summary stage.
- `app.reserve_meeting_date_str()` stops two meetings for the same trainee from
  picking the same `date_str` (files aren't written until later, so disk-based
  dedup alone isn't enough — hence `next_meeting_date_str(exclude=...)`).

**There is no live transcription.** Transcribing the first 60 s was only ever a
smoke signal that the mic worked, and it competed with a previous meeting's
diarization for the GPU. The mic-check phase already proves the audio path, so the
recording screen now shows only Action Items and Last Summary, `AudioRecorder.start()`
takes no `on_chunk`, and the fallback chain is diarize → windowed full-audio Whisper
(no third rung).

## Durable lab knowledge

A **second Claude call** over the same transcript, extracting reusable facts about
how the lab works — where equipment lives, who to ask about what, undocumented
quirks and their workarounds, working protocol values, access and logistics. Written
to `lab_knowledge/{date_str}_{Name}_LabKnowledge.md`, one file per meeting so each
fact keeps its provenance. Not emailed: the intended reader is an AI answering lab
questions later, not a human.

Why a separate call rather than a section of the summary: the summary prompt is
brevity-biased and this one is inclusion-biased, so sharing a prompt makes the two
objectives compete. Separate also means a failure here can't touch the summary, and
the extractor can be re-run over an old transcript alone. Cost is ~$0.07/meeting at
Sonnet 4.6 rates. Prompt caching does not help — caching is a prefix match rendered
`tools → system → messages`, and the two calls need different system prompts, so the
transcript sits behind a differing prefix and can never hit.

Runs in `pipeline._extract_lab_knowledge()` **after** the email (so it can never
delay delivery) and **after** the speaker relabel, with `_apply_speaker_map()`
applied to the in-memory transcript so bullets name real people instead of
"Speaker 2". Wrapped in try/except — it is a side artifact and never fails the job.

**The organizing principle is "steady state, not news."** A durable fact is one
nobody has to maintain — "the PLA printer is an Ultimaker and its slicer is Cura" is
still true next year. News (an order that hasn't arrived, a part not yet bought, an
option priced and rejected) goes stale unmaintained and ends up asserting things that
are false. The prompt makes this three explicit checks: would the bullet need editing
later to stay true; can it be stated without a time qualifier; does it describe what
the lab actually has, does, or uses.

Prompt notes, all of which came from testing against real transcripts:
- It emits `NO_LAB_KNOWLEDGE` when there is nothing reusable, and no file is
  written. Early versions emitted it far too eagerly (3 of 4 real transcripts,
  including two 40k-char ones), because a long "Do NOT include" list plus explicit
  permission to find nothing led it to write off any project discussion. The prompt
  now states that project discussions still contain reusable facts, and gives
  reusable/not-reusable example pairs.
- The exclusions name their failure modes concretely (dated deadlines, order status,
  absences, rejected options, grant argumentation, per-animal results) because
  abstract versions of the same rules did not land.
- **Do not authorize a temporal hedge.** An earlier version told the model to keep
  tentative items and mark them "as of this conversation" — meant for epistemic
  doubt about a durable fact, but the model used it to smuggle in transient status
  ("the cameras have not yet arrived as of this conversation"). Every leaked bullet
  carried that phrase. The prompt now splits the two kinds of uncertainty and turns
  the time qualifier into a drop signal rather than a licence.
- "When in doubt, include" must be scoped to durability, or it overrides the
  exclusions. It now reads: be generous about whether a *durable* fact is
  interesting; exclude when the doubt is about whether it is durable at all.
- The user prompt states which label is the professor and which is the lab member;
  without that it inverted the two roles.
- Residual behavior: grant-writing meetings still yield some of the proposal's own
  aims and framing. Durable grant-writing *practice* ("scope a causal aim with exact
  mouse and session counts") is genuinely wanted; this specific proposal's argument
  is not, and the line between them is the fuzziest part of the prompt. Look here
  first if the base gets noisy.

## Resource caps (keeping the desktop usable)

The Titan V is both the compute GPU and the display adapter, and ~30 always-on
apps (Chrome, Teams, Slack, Spotify…) hold VRAM for compositing. When a CUDA
allocation can't be satisfied, Windows' WDDM driver does **not** raise an OOM —
it evicts and pages GPU memory over PCIe, which freezes the whole desktop for
minutes. That was the cause of the multi-minute hangs during post-meeting
processing. `processing/gpu_budget.py` holds all the countermeasures:

- **`GPU_LOCK`** — one global lock; Whisper and pyannote never compute at once.
- **Cache release, never model relocation** — the real problem was torch's caching
  allocator keeping its high-water mark (746 MiB reserved-but-unused after a
  10-minute diarization, scaling with length) because nothing called
  `empty_cache()`. `diarizer.release_cache()` and the end of
  `build_transcript_for_summary()` return it. **Both models stay resident on
  purpose.** `Transcriber.release_gpu()` / `ensure_gpu()` exist and are tested
  (1874 → 414 MiB) but are deliberately unused; wire them in only if VRAM
  pressure returns.

  ⚠️ **The cautionary tale.** An earlier `Diarizer.release_gpu()` also moved
  pyannote to CPU after each meeting — and nothing moved it back, so every
  meeting after the first in a session diarized on CPU. Diarization went from
  **98 seconds to 48 minutes–3 hours**; summaries arrived ~10 hours late. The log
  signature was 33 "pipeline loaded on cuda" lines against only 2 "diarizer
  released" (the release short-circuits once `device_str == "cpu"`). Residency was
  never worth reclaiming: pyannote's weights are ~110 MiB against that 746 MiB of
  cache. `Diarizer.ensure_device()` now re-plans the device before every
  diarization, so a one-off VRAM squeeze can't strand it on CPU for the session,
  and a CPU run logs a loud warning.
- **`apply_vram_cap()`** — hard cap on torch's share, derived from VRAM *actually
  free* right now, not a static fraction of the card. Over the cap, pyannote
  raises a catchable `OutOfMemoryError` and the pipeline falls back to a plain
  transcript — no freeze.
- **`plan_device()`** — below `gpu_min_free_gib`, diarization runs on CPU. Much
  slower, but the machine stays usable and the log says why.
- **`apply_cpu_limits()` + `cpu_threads=`** — caps torch and ctranslate2 threads.
  This is an 8-core 2.1 GHz Xeon; the all-cores default starves the UI.
  `main.py` also sets `OMP/MKL/OPENBLAS_NUM_THREADS` before torch is imported —
  keep torch out of module-scope imports or that stops working.
- **`low_priority()`** — below-normal process priority for the heavy phase.
  Deliberately slows the app's own GUI too; the desktop wins.
- **`yield_gpu()`** — brief pause between segment transcriptions so the display
  driver gets time slices. Costs seconds per meeting.
- **`transcribe_long()`** — the full-audio fallback is windowed
  (`transcribe_window_seconds`) so a 90-minute meeting isn't one 345 MB
  allocation.

If processing is unexpectedly slow, check `meetingtracker.log` for the
`VRAM [tag]` lines and whether `plan_device` chose CPU.

### Diagnosing VRAM with gpu_report.py

`nvidia-smi` prints `[N/A]` for per-process memory under Windows' WDDM driver, so
it cannot tell you who is holding VRAM. `gpu_report.py` reads the Windows GPU
performance counters (Task Manager's source) instead:

```
python gpu_report.py             # snapshot: per-process GPU MiB, sorted
python gpu_report.py --watch 120  # sample over time; flags GROWING processes
```

Measured on this machine (Titan V, whisper `medium` float16):

| State | Process holds |
|---|---|
| bare process, no CUDA yet | 0 MiB |
| Whisper loaded (every instance, from startup) | ~1780 MiB |
| \+ pyannote loaded | ~1890 MiB |
| mid-diarization peak (10 min audio) | ~1170 MiB, scales with length |
| after the pipeline completes | ~1140 MiB (cache released, models resident) |

An idle instance holds ~1.9 GiB — Whisper's weights plus a ~410 MiB per-process
CUDA context — and that is now the steady state by design. What used to accumulate
on top of it was torch's retained high-water mark; `release_torch_cache()` returns
that. This was **retention, not an unbounded leak**, which is why `gpu_report.py
--watch` shows such a process as flat rather than GROWING.

The CUDA context is irreducible without exiting the process, so two concurrent
instances cost it twice plus two of everything else: **run one instance.**

## Performance notes

Benchmarked (Titan V, CUDA 12.6, PyTorch 2.11.0+cu126):
- Whisper small,  20s chunk: RTF 0.012× (CPU was ~0.43×)
- Whisper medium, 20s chunk: RTF 0.020× (CPU was 0.61×)

pyannote also runs on CUDA; `num_speakers` is passed explicitly to skip the
speaker-counting step. The recording UI has a small "Speakers" entry (default 2)
that feeds this through.

## Common gotchas

- pyannote 3.1 returns a `DiarizeOutput` wrapper; the annotation is at
  `result.speaker_diarization`.
- Always pass audio to pyannote as `{"waveform": tensor, "sample_rate": int}` to
  bypass torchcodec/ffmpeg.
- `_pipeline` is not a plain nn.Module — don't call `.parameters()` on it.
- `Tk.config` is a built-in method, so the root window's config object is stored
  as `self.config_` (trailing underscore).
