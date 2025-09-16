import requests
import time
import numpy as np
import torch
import base64
import json
import traceback
import uvicorn
import func_timeout
from func_timeout import func_set_timeout
from tools.log import log,Loggers
from tools.save_cloud import get_s3_client
import os
from fastapi import FastAPI, UploadFile, Form, File, Body
from fastapi.responses import StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi import FastAPI, Response, File, UploadFile, Form, Request
import re
from pydub import AudioSegment
import io

ark_mode = os.getenv("ark")
app = FastAPI()
# set cross region allowance
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"])
u = get_s3_client()

@func_set_timeout(1)#设定函数超执行时间_
def update_mp3(wav, userRequestId):
    if ark_mode == "prod":
        log.info(f"上传音频....")
        c = u.put_file(
            wav,
            f"nc_0909_prod/" + str(userRequestId) + ".mp3",
            "audio/mpeg",
        )
        log.info(f"上传音频至: {c} 成功")

def call_timestampe(orig_text,audio_base64):

    url = "http://aiplatform-gn-uat.inneryiche.com/tts_timestampe"
    inputs = {
        "orig_text": orig_text,
        "audio_bytes64":audio_base64,
    }
    input_data = {
        "data": {
            "Input": inputs,
        }
    }
    response = requests.post(url, json=input_data).json()

    return response


def chunk_text(text, max_chars=135):
    """
    Splits the input text into chunks, each with a maximum number of characters.
    """
    chunks = []
    current_chunk = ""
    # Split the text into sentences based on punctuation followed by whitespace
    sentences = re.split(r"(?<=[;:,.!?])\s+|(?<=[；：，。！？])", text)

    for sentence in sentences:
        if len(current_chunk.encode("utf-8")) + len(sentence.encode("utf-8")) <= max_chars:
            current_chunk += sentence + " " if sentence and len(sentence[-1].encode("utf-8")) == 1 else sentence
        else:
            if current_chunk:
                chunks.append(current_chunk.strip())
            current_chunk = sentence + " " if sentence and len(sentence[-1].encode("utf-8")) == 1 else sentence

    if current_chunk:
        chunks.append(current_chunk.strip())

    return chunks


def text_to_speech(text, spk, speed_factor, volume, target_sample_rate=16000):
    # 将文本切分成多个块
    text_chunks = chunk_text(text)
    
    all_audio_segments = []   # 直接存储字节数据
    total_duration = 0.01  # 总时长
    for i, chunk in enumerate(text_chunks):
        print(f"处理第 {i+1}/{len(text_chunks)} 个文本片段")
        # 构建单个片段的请求数据
        inputs = {
            "text": chunk,
            "speaker": spk,
            "speed_factor": speed_factor,
            "volume": volume,
        }
        request_data = {
            "inputs": [
                {
                    "name": "input",
                    "shape": [1, 1],
                    "datatype": "BYTES",
                    "data": [json.dumps(inputs, ensure_ascii=False)]
                },
            ],
            "outputs": [{"name": "waveform"}]
        }
        
        try:
            # 发送请求到TTS服务
            res = requests.post(
                url="http://localhost:8000/v2/models/f5_tts/versions/1/infer",
                json=request_data
            ).json()
            
            # 解码音频数据
            data = res["outputs"][0]["data"][0]
            audio_bytes = base64.b64decode(data)

            # 使用pydub加载音频数据
            audio_segment = AudioSegment.from_file(
                io.BytesIO(audio_bytes), 
                format="mp3"
            )

            # 记录时长
            chunk_duration = len(audio_segment) / 1000  # 转换为秒
            total_duration += chunk_duration
            print(f"片段 {i+1} 时长: {chunk_duration:.2f} 秒")
            
            all_audio_segments.append(audio_segment)

        except Exception as e:
            print(f"处理片段 {i+1} 时出错: {str(e)}")
    
    # 检查是否有有效音频
    if not all_audio_segments:
        print("所有文本片段处理失败，没有生成任何音频数据")
        return None, 0
    # 合并音频片段
    combined = AudioSegment.empty()
    for segment in all_audio_segments:
        combined += segment
    
    # 导出为指定格式的字节数据
    buffer = io.BytesIO()
    combined.export(buffer, format="mp3")
    final_audio = buffer.getvalue()
    
    print(f"合并后总时长: {total_duration:.2f} 秒")
    return final_audio, total_duration

@app.post("/call_ch_tts_jiasu")
async def inference_tts(request: Request):

    try:
        t0 = time.time()
        req = await request.body()
        input_data = json.loads(req)["data"]["Input"]
        req = json.loads(req.decode('utf-8'))
        userRequestId = req.get("userRequestId", "test")
        log.info(f"req:{req}")
        orig_text = input_data.get("orig_text","")
        text = input_data.get("text", "")
        spk = input_data.get("speaker", "nc_dujia_1_v3")
        speed_factor = input_data.get("speed_factor", 1.0)
        volume = input_data.get("volume", 0)

        # 根据产品反馈的响度调整
        if spk in ["nc_5118_v3","nc_xiaoxiao_v3","nc_yunxia_v3","nc_xiaoyin_v3","nc_4149_v3","nc_4195_v3","nc_dujia_6","nc_dujia_2"]:
            volume += 3
        if spk in ["nc_yunjian_v3","nc_yunyang_v3","nc_yunxi_v3","nc_dujia_1"]:
            volume += 6
        if speed_factor < 0.5 or speed_factor > 2.0:
            speed_factor = 1.0

        text = text.replace("！", ".").replace("!", ".")
        log.info(f'Generating speech for {spk}')
        
        audio_bytes,total_duration = text_to_speech(text=text,spk=spk,speed_factor=speed_factor,volume=volume)
    
        # 保存音频至云端。
        if userRequestId:
            try:
                update_mp3(audio_bytes, userRequestId)
            except func_timeout.exceptions.FunctionTimedOut:
                log.info('执行函数超时')
        cost_time = str(time.time() - t0)
        log.info("cost time : " + cost_time)
        rtf = float(cost_time) / total_duration
        log.info(f"rtf: {rtf}")
        req["data"]["Input"]["cost_time"] = cost_time
        req["data"]["Input"]["rtf"] = rtf
        log.info(f"final req: {req}")

        try:
            output_data = call_timestampe(orig_text,base64.b64encode(audio_bytes).decode('utf-8'))
        except Exception as e:
            # 对时间戳报错的处理逻辑
            log.exception(traceback.format_exc())
            # output_dict = {'audio': data}
            # output_data = {
            #     "traceId": "7788ed19-8e6d-423d-b4ed-7a23123d3c2f",
            #     "code": 0,
            #     "message": "Success",
            #     "userRequestId": userRequestId,
            #     "version": "nc_yc_tts_v3",
            #     'data': {
            #         'Audio':output_dict,
            #         'subtitles':None
            #     } 
            # }
        output_dict = {'audio': base64.b64encode(audio_bytes).decode('utf-8')}
        response = {
            "traceId": "7788ed19-8e6d-423d-b4ed-7a23123d3c2f",
            "code": 0,
            "message": "Success",
            "userRequestId": userRequestId,
            "version": "nc_yc_tts_v3",
            'data': {
                "Audio":output_dict
            }
        }
        # response = {
        #     "traceId": "7788ed19-8e6d-423d-b4ed-7a23123d3c2f",
        #     "code": 0,
        #     "message": "Success",
        #     "userRequestId": userRequestId,
        #     "version": "nc_yc_tts_v3",
        #     'data': output_data['data']
        # }
        return response
        
    except Exception as e:
        torch.cuda.empty_cache()
        log.exception(traceback.format_exc())
        return {
            "traceId": "7788ed19-8e6d-423d-b4ed-7a23123d3c2f",
            "code": 1500,
            "message": e,
            "userRequestId": userRequestId,
            "version": "nc_yc_tts_v3",
        }
if __name__ == '__main__':
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=50005)