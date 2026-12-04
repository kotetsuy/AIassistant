import asyncio, json, subprocess, sys, time
from pathlib import Path
import aiohttp
import numpy as np
import soundfile as sf

ROOT = Path(__file__).parent
QUESTIONS = json.loads((ROOT / 'qwen4.json').read_text())['results']
QUESTIONS[18] = {'question': '5冊の本から2冊を友達に貸しました。手元に残るのは何冊ですか？', 'expected': '3'}

async def generate():
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=120)) as s:
        for i, row in enumerate(QUESTIONS):
            text = row['question']
            async with s.post('http://127.0.0.1:50021/audio_query', params={'text': text, 'speaker': 2}) as r:
                r.raise_for_status(); query = await r.json()
            async with s.post('http://127.0.0.1:50021/synthesis', params={'speaker': 2}, json=query) as r:
                r.raise_for_status(); audio = await r.read()
            src=ROOT / f'input-{i+1:02d}-original.wav'; src.write_bytes(audio)
            subprocess.run(['ffmpeg','-hide_banner','-loglevel','error','-y','-i',str(src),'-ar','16000','-ac','1',str(ROOT / f'input-{i+1:02d}.wav')],check=True)
            print('generated',i+1,flush=True)

async def run(label):
    results=[]
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=240)) as session:
        for i in range(21):
            idx = 0 if i == 0 else i-1
            row = QUESTIONS[idx]; audio,sr=sf.read(ROOT / f'input-{idx+1:02d}.wav',dtype='float32'); assert sr==16000
            events=[]; timing={}
            async with session.ws_connect('http://127.0.0.1:18000/ws') as watch:
                async def observer():
                    async for msg in watch:
                        if msg.type != aiohttp.WSMsgType.TEXT: continue
                        e=json.loads(msg.data); typ=e.get('type')
                        if typ=='speak' and 'first' not in timing: timing['first']=time.perf_counter()
                        if typ=='speak': e.pop('audio',None); e.pop('visemes',None); e.pop('vtimes',None); e.pop('vdurations',None)
                        events.append(e)
                        if typ=='turn_end': return
                task=asyncio.create_task(observer())
                async with session.ws_connect('http://127.0.0.1:18000/stt_chat_stream?speaker_id=3') as ws:
                    for j in range(0,len(audio),1600):
                        await ws.send_bytes(audio[j:j+1600].astype('<f4').tobytes()); await asyncio.sleep(0.1)
                    timing['end']=time.perf_counter(); await ws.send_json({'type':'end'})
                    done=None
                    async for msg in ws:
                        if msg.type==aiohttp.WSMsgType.TEXT:
                            e=json.loads(msg.data)
                            if e.get('type') in ('done','error'): done=e; break
                await asyncio.wait_for(task,timeout=30)
            item={'question':row['question'],'expected':row['expected'],'audio_duration_sec':len(audio)/sr,'latency_ms':(timing['first']-timing['end'])*1000 if 'first' in timing else None,'response':done,'events':events}
            if i:
                results.append(item); (ROOT / f'voice-{label}.json').write_text(json.dumps({'conditions':{'path':'three-vrm /stt_chat_stream','latency':'audio end to first speak broadcast','input':'VOICEVOX speaker 2 synthetic speech, 16 kHz, sent in real time','output_speaker':3,'temperature':0.7,'warmups':1},'results':results},ensure_ascii=False,indent=2))
            print(label,'warmup' if i==0 else i,round(item['latency_ms'] or 0),str(done)[:350],flush=True)

asyncio.run(generate() if sys.argv[1]=='generate' else run(sys.argv[1]))
