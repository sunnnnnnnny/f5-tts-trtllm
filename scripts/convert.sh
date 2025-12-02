# ch config
model=F5TTS_v1_Base
F5_TTS_HF_DOWNLOAD_PATH=/models/F5/ch_model/F5-TTS
F5_TTS_TRT_LLM_CHECKPOINT_PATH=/models/F5/ch_model/trtllm_ckpt
F5_TTS_TRT_LLM_ENGINE_PATH=/models/F5/ch_model/f5_trt_llm_engine

# sg config
model=F5TTS_v1_Base
F5_TTS_HF_DOWNLOAD_PATH=/models/F5/sg_model/F5-TTS_sg
F5_TTS_TRT_LLM_CHECKPOINT_PATH=/models/F5/sg_model/trtllm_ckpt
F5_TTS_TRT_LLM_ENGINE_PATH=/models/F5/sg_model/f5_trt_llm_engine


# malay config
model=F5TTS_v1_Base
F5_TTS_HF_DOWNLOAD_PATH=/models/F5/malay_model/F5-TTS_malay
F5_TTS_TRT_LLM_CHECKPOINT_PATH=/models/F5/malay_model/trtllm_ckpt
F5_TTS_TRT_LLM_ENGINE_PATH=/models/F5/malay_model/f5_trt_llm_engine


# malay config
model=F5TTS_Base
F5_TTS_HF_DOWNLOAD_PATH=/models/F5/f5tts_base/
F5_TTS_TRT_LLM_CHECKPOINT_PATH=/models/F5/f5tts_base/trtllm_ckpt
F5_TTS_TRT_LLM_ENGINE_PATH=/models/F5/f5tts_base/f5_trt_llm_engine

echo "Converting checkpoint"
python3 ./scripts/convert_checkpoint.py \
        --pytorch_ckpt "$F5_TTS_HF_DOWNLOAD_PATH/$model/model_1200000.safetensors" \
        --output_dir "$F5_TTS_TRT_LLM_CHECKPOINT_PATH" --model_name $model

trtllm-build --checkpoint_dir $F5_TTS_TRT_LLM_CHECKPOINT_PATH \
      --max_batch_size 8 \
      --output_dir $F5_TTS_TRT_LLM_ENGINE_PATH --remove_input_padding disable

