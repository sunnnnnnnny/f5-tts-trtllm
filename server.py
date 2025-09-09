    import requests
import time
import numpy as np
import base64
import json



@app.post("/inference_tts")
async def inference_tts(request: RequestWrapper):
    inputs = {
        # "text": "I don't really care what you call me. I've been a silent spectator, watching species evolve, empires rise and fall. But always remember, I am mighty and enduring.",
        "text": "第五代车型更进一步，轴距加长至2820mm，空间表现卓越。",#动力系统全面升级，兼顾性能与经济性，满足多样化需求。科技配置丰富，如HUD、自适应巡航等，提升驾驶体验。安全配置全面，荣获多项安全认证，保障驾乘人员安全。奥迪A4L销量表现，证明其在豪华车市场的竞争力。结合科技、空间与安全，A4L成为B级豪华轿车标杆。销量数据反映消费者对A4L品质与价值的认可。豪华B级车市场，奥迪A4L销量表现令人瞩目。",
        "speaker": "nc_4189_v3",
        "speed_factor": 1.0,
        "volume": 0,
        "userRequestId": "111111",
    }
    request_data = {
        "inputs": [
            {
                "name": "input",
                "shape": [1,1],
                "datatype": "BYTES",
                "data": [json.dumps(inputs, ensure_ascii=False)]
            },
        ],
        "outputs": [{"name": "waveform"}]
    }
    for i in range(1):
        import time
        a = time.time()
        res = requests.post(url="http://localhost:8000/v2/models/f5_tts/versions/1/infer", json=request_data)  
        # res = requests.post(url="http://aiplatform-gn.inneryiche.com/v2/models/f5_tts/infer", json=request_data)
        print(time.time() - a )

        res = res.json()
        audio = res["outputs"][0]["data"]

        audio_data = base64.b64decode(audio[0])
        with open('output_audio'+str(i)+'.mp3','wb') as f:
            f.write(audio_data)
    

    



    