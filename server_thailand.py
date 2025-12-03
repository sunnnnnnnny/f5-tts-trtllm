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

def tts_replace(text, ark_mode="prod", data_type="malay_tts", userRequestId=""):
    header = {"Token": "ae15bfd45069400c86d8f5571c521728"}

    if ark_mode == "prod":
        # host = "http://aiplatform-gn-uat.inneryiche.com/arges/taskflow/infer"  # 预发环境
        host = "http://aiplatform-pbs.inneryiche.com/arges/taskflow/infer"  # 生产环境
    else:
        host = "http://aiplatform-gn-uat.inneryiche.com/arges/taskflow/infer"  # 预发环境

    input_data = {
        "appId": "fbdd0248-ad1b-4041-a777-95960c0264ml",
        "userId": "IN0001",
        "userRequestId": userRequestId,
        "data": {
            "info": {
                "org_txt": text,
                "type": data_type,
            }
        },
    }
    result = text
    try:
        response = requests.post(host, json=input_data, headers=header).json()
        if response["code"] == 0:
            result = response["data"]["info_res"]["result"]
    except Exception as e:
        print("error")

    return result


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


def text_to_speech(text, spk, speed_factor, volume,audio_type, target_sample_rate=16000):
    # 将文本切分成多个块
    text_chunks = chunk_text(text)
    
    all_audio_segments = []   # 直接存储字节数据
    total_duration = 0.01  # 总时长
    for i, chunk in enumerate(text_chunks):
        log.info(f"处理第 {i+1}/{len(text_chunks)} 个文本片段")
        # 构建单个片段的请求数据
        inputs = {
            "text": chunk,
            "speaker": spk,
            "speed_factor": speed_factor,
            "volume": volume,
            "audio_type":audio_type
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
                io.BytesIO(audio_bytes)
            )

            # 记录时长
            chunk_duration = len(audio_segment) / 1000  # 转换为秒
            total_duration += chunk_duration
            print(f"片段 {i+1} 时长: {chunk_duration:.2f} 秒")
            
            all_audio_segments.append(audio_segment)

        except Exception as e:
            log.error(f"处理片段 {i+1} 时出错: {str(e)}")
            raise
    
    # 合并音频片段
    combined = AudioSegment.empty()
    for segment in all_audio_segments:
        combined += segment
    
    # 导出为指定格式的字节数据
    buffer = io.BytesIO()
    # combined.export(buffer, format=audio_type)
    if audio_type == "opus":
        combined.export(
            buffer,
            format=audio_type,
            bitrate="256k",
            parameters=[
                "-strict", "-2", 
                "-page_duration", "20",          # 分页时长
                "-frame_duration", "20",         # Opus 帧时长
                # "-application", "audio",         # 优化模式（voip/audio）
                # "-vbr", "on",                    # 启用可变比特率
                # "-compression_level", "10"       # 最高压缩质量
            ]
        )
    else:
        combined.export(buffer, format=audio_type)      
    final_audio = buffer.getvalue()
    
    log.info(f"合并后总时长: {total_duration:.2f} 秒")
    return final_audio, total_duration

@app.post("/call_thailand_tts")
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
        spk = input_data.get("speaker", "elven_1")
        speed_factor = input_data.get("speed_factor", 1.0)
        volume = input_data.get("volume", 0)
        audio_type = input_data.get("audio_type", "mp3")
        if spk == "Saidah":
            volume -= 3
        if spk == "Saidah" or spk == "live_ace_mistermotor_1":
            speed_factor == 0.95
        if speed_factor < 0.5 or speed_factor > 2.0:
            speed_factor = 1.0



        text = text.replace("！", ".").replace("!", ".")
        # text = tts_replace(
        #     text=text,
        #     ark_mode=ark_mode,
        #     data_type="malay_tts",
        #     userRequestId=userRequestId,
        # )
        log.info(f'Generating speech for {spk}')

        audio_bytes,total_duration = text_to_speech(text=text,spk=spk,speed_factor=speed_factor,volume=volume,audio_type=audio_type)
        # inputs = {
        #     "text": text,
        #     "speaker": spk,
        #     "speed_factor": speed_factor,
        #     "volume": volume,
        #     "audio_type":audio_type,
        # }
        # request_data = {
        #     "inputs": [
        #         {
        #             "name": "input",
        #             "shape": [1,1],
        #             "datatype": "BYTES",
        #             "data": [json.dumps(inputs, ensure_ascii=False)]
        #         },
        #     ],
        #     "outputs": [{"name": "waveform"}]
        # }
        # try:

        #     res = requests.post(url="http://localhost:8000/v2/models/f5_tts/versions/1/infer", json=request_data).json()
        #     # res = requests.post(url="http://aiplatform-gn.inneryiche.com/v2/models/f5_tts/infer", json=request_data)
        #     data = res["outputs"][0]["data"][0]
        #     audio_data = base64.b64decode(data)
        #     total_bits = len(audio_data) * 8
        #     duration = total_bits / (32 * 1000)
        #     print(f"Audio duration: {duration} seconds")
        # except Exception as e:
        #     torch.cuda.empty_cache()
        #     log.exception(traceback.format_exc())
        #     return {
        #         "traceId": "7788ed19-8e6d-423d-b4ed-7a23123d3c2f",
        #         "code": 1500,
        #         "message": "TTS error",
        #         "userRequestId": userRequestId,
        #         "version": "nc_yc_tts_v3",
        #     }
        # 保存音频至云端。
        if userRequestId:
            try:
                update_mp3(audio_bytes, userRequestId)
            except func_timeout.exceptions.FunctionTimedOut:
                log.info('执行函数超时')
                # raise
        cost_time = str(time.time() - t0)
        log.info("cost time : " + cost_time)
        rtf = float(cost_time) / total_duration
        log.info(f"rtf: {rtf}")
        req["data"]["Input"]["cost_time"] = cost_time
        req["data"]["Input"]["rtf"] = rtf
        req["data"]["Input"]["text"] = text
        log.info(f"final req: {req}")
        output_dict = {'audio': base64.b64encode(audio_bytes).decode('utf-8')}
        response = {
            "traceId": "7788ed19-8e6d-423d-b4ed-7a23123d3c2f",
            "code": 0,
            "message": "Success",
            "userRequestId": userRequestId,
            "version": "thailand_tts_v1",
            'data': {
                "Audio":output_dict
            }
        }
        return response
        
    except Exception as e:
        torch.cuda.empty_cache()
        log.exception(traceback.format_exc())
        return {
            "traceId": "7788ed19-8e6d-423d-b4ed-7a23123d3c2f",
            "code": 1500,
            "message": e,
            "userRequestId": userRequestId,
            "version": "thailand_tts_v1",
        }
if __name__ == '__main__':
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=50005)
