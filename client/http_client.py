import requests
import time
import numpy as np
import base64
import json

if __name__ == "__main__":
    inputs = {
        "text": "这款豪华S U V凭借卓越性能和科技配置，赢得了市场认可。其二点零T和三点零T发动机版本，满足不同消费者需求。",
        "speaker": "nc_4100_v3",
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
    import time
    a = time.time()
    url = "http://aiplatform-gn.inneryiche.com/v2/models/f5_tts/infer"
    # url = "http://localhost:8000/v2/models/f5_tts/versions/1/infer",
    res = requests.post(url=url, json=request_data)
    print(time.time() - a )

    output = res.json()["outputs"][0]['data'][0]
    # import pdb;pdb.set_trace()
    # output = json.loads()
    audio_data = base64.b64decode(output)  # base64.b64decode(audio))
    with open('/sharedir/nlp/workspace/guohu/project/tts_server/f5-tts-trtllm/client/output/demo.mp3','wb') as f:
        f.write(audio_data)
    # print(output["message"])
    # for i, mask in enumerate(output['mask_output']):
    #     decoded_bytes = base64.b64decode(mask)
    #     image = cv2.imdecode(np.frombuffer(decoded_bytes, np.uint8), cv2.IMREAD_COLOR)
    #     cv2.imwrite(f"trt_mask{i}.jpg", image)



