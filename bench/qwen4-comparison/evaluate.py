import json, os, statistics, sys, time, urllib.request
from pathlib import Path

questions = [
('日本で一番長い川は何ですか？','信濃川'),('日本の首都はどこですか？','東京'),('水の化学式は何ですか？','H2O'),('太陽系で最も大きい惑星は何ですか？','木星'),('1時間45分は何分ですか？','105'),('税込1100円の商品を税率10%で税抜にすると何円ですか？','1000'),('12個のりんごを3人に等しく分けると1人何個ですか？','4'),('時速60kmで2時間半走ると何kmですか？','150'),('3、6、9、12の次の数は？','15'),('2、4、8、16の次の数は？','32'),('すべての猫は動物です。タマは猫です。タマは動物ですか？','はい'),('AはBより背が高く、BはCより背が高い。最も背が低いのは誰？','C'),('今日が月曜日なら10日後は何曜日ですか？','木曜日'),('2024年2月は何日までありますか？','29'),('日本語の「犬」を英語で何と言いますか？','dog'),('英語の apple は日本語で何ですか？','りんご'),('赤信号では横断歩道を渡ってよいですか？','いいえ'),('1メートルは何センチメートルですか？','100'),('5冊の本があり、2冊を借りました。手元に残るのは何冊ですか？','3'),('富士山は日本の何という島にありますか？','本州')]
system='あなたはオリジナルキャラです。名前はコテコ。一人称は「コテコ」、元気いっぱいの明るい女の子として、「〜だよ！」「〜だね！」のような弾んだ口調で、親しみやすく簡潔に話してください。'
out=Path(__file__).parent/(sys.argv[1]+'.json')
port = int(os.environ.get('LLAMA_PORT', '19931'))
def call(q):
    data=json.dumps({'messages':[{'role':'system','content':system},{'role':'user','content':q}],'temperature':0.7,'max_tokens':512,'stream':True,'chat_template_kwargs':{'enable_thinking':False},'cache_prompt':False},ensure_ascii=False).encode()
    req=urllib.request.Request(f'http://127.0.0.1:{port}/v1/chat/completions',data=data,headers={'Content-Type':'application/json'})
    start=time.perf_counter(); first=None; answer=''; finish=None
    with urllib.request.urlopen(req,timeout=180) as response:
        for line in response:
            if not line.startswith(b'data: '): continue
            raw=line[6:].strip()
            if raw==b'[DONE]': break
            event=json.loads(raw); choice=event.get('choices',[{}])[0]; delta=choice.get('delta',{}); content=delta.get('content') or ''
            if content and first is None: first=(time.perf_counter()-start)*1000
            answer+=content; finish=choice.get('finish_reason') or finish
    return {'ttft_ms':first,'answer':answer,'finish_reason':finish,'total_ms':(time.perf_counter()-start)*1000}
call('こんにちは。')
rows=[]
for i,(q,expected) in enumerate(questions):
    row={'question':q,'expected':expected,**call(q)}; rows.append(row)
    out.write_text(json.dumps({'conditions':{'system':system,'temperature':0.7,'max_tokens':512,'thinking':False,'cache_prompt':False,'warmups':1,'ttft':'request to first nonempty content'},'results':rows},ensure_ascii=False,indent=2))
    print(i+1,round(row['ttft_ms'] or 0),row['answer'],flush=True)

times = [row['ttft_ms'] for row in rows]
if any(t is None for t in times):
    sys.exit('Missing content in at least one response. Check the output JSON.')
print(f'TTFT (n={len(times)}): mean {statistics.mean(times):.1f} ms, '
      f'median {statistics.median(times):.1f} ms, range {min(times):.1f}–{max(times):.1f} ms')
