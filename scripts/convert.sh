

model=F5TTS_v1_Base
F5_TTS_HF_DOWNLOAD_PATH=/models/F5/F5-TTS
F5_TTS_TRT_LLM_CHECKPOINT_PATH=/models/F5/trtllm_ckpt
F5_TTS_TRT_LLM_ENGINE_PATH=/models/F5/f5_trt_llm_engine

echo "Converting checkpoint"
python3 ./scripts/convert_checkpoint.py \
        --timm_ckpt "$F5_TTS_HF_DOWNLOAD_PATH/$model/model_30000.pt" \
        --output_dir "$F5_TTS_TRT_LLM_CHECKPOINT_PATH" --model_name $model

trtllm-build --checkpoint_dir $F5_TTS_TRT_LLM_CHECKPOINT_PATH \
      --max_batch_size 8 \
      --output_dir $F5_TTS_TRT_LLM_ENGINE_PATH --remove_input_padding disable


