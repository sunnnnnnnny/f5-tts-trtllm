
# ark 地址
https://ark.bitautotech.com/app/pipeline/53622/f5-tts-trtllm


# docker
hub.bitautotech.com/nlp/tts-server:f5-tts-trtllm-v1


# conver model
 - 替换要更新的模型"$F5_TTS_HF_DOWNLOAD_PATH/$model/model_30000.pt"
bash scripts/convert.sh


# server
```
rm ./model_repo/vocoder/1/vocoder.plan && ln -s /models/F5/vocos-mel-24khz/vocos_vocoder.plan  ./model_repo/vocoder/1/vocoder.plan && tritonserver --model-repository=/models/F5/model_repo
```

# client 
python3 client/http_client.py


