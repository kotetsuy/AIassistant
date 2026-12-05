# Haas-ja-v1.0 ROCm 音声対話の検証

2026-12-05。Ryzen AI Max+ 395 / Radeon 8060S、ROCm 版 PyTorch 2.8、Triton 3.4、flash-linear-attention 0.5.2 / fla-core 0.5.2。Haas-ASR commit `acc614f68769dcbfae9dba96b48439c4a66295af`、公式 Haas-ja-v1.0、Qwen3.6、VOICEVOX 出力。既存の合成日本語音声20問をウォームアップ後に各1回測定。

| 指標 | Haas | Parakeet 会話版 |
| --- | ---: | ---: |
| 最初の発話までの中央値 | 839 ms | 614 ms |
| 平均 | 942 ms | 620 ms |
| 最小〜最大 | 405〜2782 ms | 352〜858 ms |
| 1秒超 | 5/20 | 0/20 |
| 元の質問への正答 | 20/20 | 18/20 |

音声ファイルのアップロード開始から最初の合成音声を WebSocket で受信するまでを測定。STT、LLM、TTSを含み、LLM単体のTTFTではない。別時間に各問1回の測定であり、生成結果・GPU負荷は揃っていない。

Haasは会話版Parakeetで失敗した「3、6、9、12」を正確に転写し、回答は15で正解。「2、4、8、16」は「2、4816」と転写したが、LLMが元の数列を推測し32と答えたため主質問への回答としては正解に数えた。転写は完全ではない。20問の合成音声だけでは実際の話者や雑音下の性能は判断できない。詳細は `voice-haas-qwen3.6.json`。
