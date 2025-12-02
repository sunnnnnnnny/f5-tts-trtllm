
# ark 地址
https://ark.bitautotech.com/app/pipeline/53622/f5-tts-trtllm


# docker
hub.bitautotech.com/nlp/tts-server:f5-tts-trtllm-v1_1202


# conver model
 - model可选 F5TTS_Base | F5TTS_v1_Base
 - 替换要更新的模型"$F5_TTS_HF_DOWNLOAD_PATH/$model/model_30000.pt"
 — 假如服务 gpu 更换，需要重新生成vocos，bash scripts/export_vocos_trt.sh *.onnx *.plan
bash scripts/convert.sh


# server
 - 修改./model_repo/f5_tts/config.pbtxt对应文件路径
```
rm ./model_repo/vocoder/1/vocoder.plan && ln -s /models/F5/vocos-mel-24khz/vocos_vocoder.plan  ./model_repo/vocoder/1/vocoder.plan && (uvicorn server:app --workers 16 --host 0.0.0.0 --port 50005 --timeout-keep-alive 80 &); && tritonserver --model-repository=./model_repo
```

# client 
python3 client/http_client.py


