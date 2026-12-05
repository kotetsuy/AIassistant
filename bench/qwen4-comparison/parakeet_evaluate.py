"""Evaluate the existing 20 voice samples through the batch voice pipeline."""
import asyncio
import json
import os
import time
from pathlib import Path

import aiohttp

ROOT = Path(__file__).resolve().parent
OUT = ROOT / os.getenv("PARAKEET_EVAL_OUTPUT", "voice-parakeet-qwen3.6.json")
BASE = os.getenv("PARAKEET_EVAL_BASE", "http://127.0.0.1:8000")
questions = json.loads((ROOT / "qwen4.json").read_text())["results"]
questions[18] = {"question": "5冊の本から2冊を友達に貸しました。手元に残るのは何冊ですか？", "expected": "3"}


async def run():
    rows = []
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=180)) as session:
        for i in range(21):
            idx = max(0, i - 1)
            path = ROOT / f"input-{idx + 1:02d}.wav"
            async with session.ws_connect(BASE + "/ws") as watch:
                events = []
                timing = {}

                async def observe():
                    async for msg in watch:
                        if msg.type != aiohttp.WSMsgType.TEXT:
                            continue
                        event = json.loads(msg.data)
                        kind = event.get("type")
                        if kind == "speak" and "first" not in timing:
                            timing["first"] = time.perf_counter()
                        for key in ("audio", "visemes", "vtimes", "vdurations"):
                            event.pop(key, None)
                        events.append(event)
                        if kind == "turn_end":
                            return

                task = asyncio.create_task(observe())
                form = aiohttp.FormData()
                form.add_field("audio", path.read_bytes(), filename=path.name, content_type="audio/wav")
                form.add_field("speaker_id", "3")
                timing["start"] = time.perf_counter()
                async with session.post(BASE + "/voice_chat_speak_stream", data=form) as response:
                    response.raise_for_status()
                    result = await response.json()
                await asyncio.wait_for(task, 60)
            row = {**questions[idx], "latency_ms": (timing["first"] - timing["start"]) * 1000,
                   "response": result, "events": events}
            if i:
                rows.append(row)
                OUT.write_text(json.dumps({"conditions": {"path": "/voice_chat_speak_stream (batch)",
                    "latency": "upload start to first speak broadcast", "input": "existing VOICEVOX speaker 2 WAV, 16 kHz",
                    "output_speaker": 3, "temperature": 0.7, "warmups": 1}, "results": rows}, ensure_ascii=False, indent=2))
            print("warmup" if not i else i, round(row["latency_ms"]), result.get("transcript"), flush=True)

asyncio.run(run())
