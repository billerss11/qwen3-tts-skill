---
name: qwen3-tts
description: Generate spoken WAV audio with the local Qwen3-TTS CustomVoice model on Windows, including narration, dialogue, and voice samples, or start its local web UI. Use for requests to speak text with Qwen3-TTS or the user's local voice setup.
---

# Qwen3-TTS

Use the existing Windows Conda environment and local CustomVoice checkpoint. Read `local.json` beside this file for `conda_exe`, `conda_prefix`, and `model_dir`. The file is machine-specific and stays out of Git. A missing checkpoint or environment calls for reporting what is missing rather than installing or downloading a replacement.

## Generate speech

1. Write the spoken text to a UTF-8 file in the task's working directory. Preserve supplied wording unless editing was requested. Put delivery instructions such as pace, emphasis, or tone in `--instruct`, separate from the text to be spoken.
2. Set `$skillDir` to the folder containing this `SKILL.md`, `$textPath` to the input file, and `$wavPath` to the requested `.wav` destination. Run this in PowerShell.

   ```powershell
   $config = Get-Content -LiteralPath (Join-Path $skillDir 'local.json') -Raw | ConvertFrom-Json
   $helper = Join-Path $skillDir 'scripts\speak.py'
   & $config.conda_exe run --no-capture-output -p $config.conda_prefix python -B $helper --text-file $textPath --output $wavPath --speaker Ryan --language English
   ```

   Select a preset speaker and language appropriate to the request. Ryan is the default English voice and Vivian is an option for Mandarin. Add `--instruct 'Calm documentary delivery with shorter pauses'` for approximate control over delivery. Use `--model-dir` to select another manually installed CustomVoice checkpoint.
3. Wait for the command to finish. It starts a loopback web service for the request, validates and saves the WAV, and reports the audio duration and generation time. Return the actual WAV and any timings the user asked for. Provide a new filename if the target already exists.

The installed 1.7B checkpoint ships with an 8,192-step limit, about 10 minutes 55 seconds of audio per request. For a long script that must finish intact, split it at natural breaks and use the same voice settings for each part. Style instructions steer delivery, including pace, with approximate control.

## Start the web UI

Run the same Conda command with `--serve` in place of the speech arguments. Keep the command running and give the user the loopback URL printed by the service. This mode uses Gradio's temporary cache for UI outputs. Use the speech command for a WAV at an explicit destination.

The Windows Conda and CUDA processes may require host execution. Use the normal execution approval mechanism if the workspace sandbox blocks them.
