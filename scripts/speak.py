"""Speak a UTF-8 text file or serve the local Qwen3-TTS CustomVoice web UI."""

import argparse
from contextlib import closing, ExitStack
import json
import os
from pathlib import Path
import shutil
import tempfile
from time import perf_counter
import wave


def checkpoint_path(override):
    if override is None:
        config_file = Path(__file__).resolve().parents[1] / "local.json"
        if not config_file.is_file():
            raise ValueError("Provide --model-dir or set model_dir in local.json beside SKILL.md.")
        config = json.loads(config_file.read_text(encoding="utf-8-sig"))
        value = config.get("model_dir") if isinstance(config, dict) else None
        if not isinstance(value, str) or not value.strip():
            raise ValueError("local.json must contain a model_dir path.")
        override = config_file.parent / Path(value).expanduser()

    checkpoint = override.expanduser().resolve()
    for filename in ("config.json", "generation_config.json", "speech_tokenizer/config.json"):
        if not (checkpoint / filename).is_file():
            raise ValueError(f"Missing checkpoint file: {checkpoint / filename}")
    config = json.loads((checkpoint / "config.json").read_text(encoding="utf-8-sig"))
    if config.get("tts_model_type") != "custom_voice":
        raise ValueError(f"Expected a Qwen3-TTS CustomVoice checkpoint at {checkpoint}")
    return checkpoint


def save_wav(source, destination):
    with wave.open(str(source), "rb") as wav:
        frames = wav.getnframes()
        rate = wav.getframerate()
        if wav.getcomptype() != "NONE" or frames < 1 or rate < 1:
            raise ValueError("The model returned an empty or invalid PCM WAV.")
        wav.setpos(frames - 1)
        if len(wav.readframes(1)) != wav.getnchannels() * wav.getsampwidth():
            raise ValueError("The model returned a truncated WAV.")

    destination.parent.mkdir(parents=True, exist_ok=True)
    with source.open("rb") as incoming:
        target = destination.open("xb")
        try:
            with target:
                shutil.copyfileobj(incoming, target)
        except BaseException:
            destination.unlink(missing_ok=True)
            raise
    return frames / rate


def run(args, text):
    checkpoint = checkpoint_path(args.model_dir)
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
    os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"
    bypass = os.environ.get("no_proxy", os.environ.get("NO_PROXY", ""))
    os.environ["no_proxy"] = os.environ["NO_PROXY"] = f"127.0.0.1,localhost,{bypass}"

    with ExitStack() as cleanup:
        if not args.serve:
            cache = cleanup.enter_context(tempfile.TemporaryDirectory(prefix="qwen3-tts-"))
            os.environ["GRADIO_TEMP_DIR"] = cache

        # Gradio and Hugging Face read their environment during import.
        import torch
        from gradio_client import Client
        from qwen_tts import Qwen3TTSModel
        from qwen_tts.cli.demo import build_demo

        tts = Qwen3TTSModel.from_pretrained(
            str(checkpoint), local_files_only=True, device_map="cuda:0",
            dtype=torch.bfloat16, attn_implementation=None,
        )
        demo = build_demo(tts, str(checkpoint), {})
        cleanup.callback(demo.close, verbose=False)
        _, url, _ = demo.queue(default_concurrency_limit=1).launch(
            server_name="127.0.0.1", share=False, inbrowser=False,
            quiet=not args.serve, prevent_thread_lock=not args.serve,
        )
        if args.serve:
            return

        # Both endpoints share a process and disk. Read the WAV from the server cache.
        with closing(Client(url, download_files=False, analytics_enabled=False, verbose=False)) as client:
            started = perf_counter()
            audio, status = client.predict(
                text, (args.language or "English").strip().title(),
                (args.speaker or "Ryan").strip().replace("_", " ").title(),
                args.instruct or "", api_name="/run_instruct",
            )
            elapsed = perf_counter() - started
        if not audio:
            raise ValueError(f"Qwen3-TTS returned no audio: {status}")
        duration = save_wav(Path(audio["path"]), args.output)
        print(f"Saved {args.output.resolve()}\nWAV duration: {duration:.2f} s\nSynthesis request: {elapsed:.2f} s")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--serve", action="store_true", help="keep the loopback web UI open")
    mode.add_argument("--text-file", type=Path, help="UTF-8 text to speak")
    parser.add_argument("--output", type=Path, help="new WAV file to write")
    parser.add_argument("--speaker", help="preset speaker (default: Ryan)")
    parser.add_argument("--language", help="spoken language (default: English)")
    parser.add_argument("--instruct", help="optional delivery instruction")
    parser.add_argument("--model-dir", type=Path, help="local CustomVoice checkpoint directory")
    args = parser.parse_args()

    text = None
    if args.serve:
        if any(value is not None for value in (args.output, args.speaker, args.language, args.instruct)):
            parser.error("--output, --speaker, --language and --instruct require --text-file")
    else:
        if args.output is None or args.output.suffix.lower() != ".wav":
            parser.error("--text-file requires --output ending in .wav")
        if os.path.lexists(args.output):
            parser.error(f"Output already exists: {args.output}")
        text = args.text_file.read_text(encoding="utf-8-sig")
        if not text.strip():
            parser.error("The text file is empty.")
    run(args, text)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, wave.Error, EOFError) as error:
        raise SystemExit(f"Error: {error}") from None
