import requests
import time
import numpy as np
import base64
import json

if __name__ == "__main__":
    inputs = {
        "text": "I don't really care what you call me. I've been a silent spectator, watching species evolve, empires rise and fall. But always remember, I am mighty and enduring.",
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
    res = requests.post(url="http://localhost:8000/v2/models/f5-tts/versions/1/infer", json=request_data)
    print(time.time() - a )

    res = res.json()
    import pdb;pdb.set_trace()
    # output = json.loads(res["outputs"][0]['data'][0])
    # print(output["message"])
    # for i, mask in enumerate(output['mask_output']):
    #     decoded_bytes = base64.b64decode(mask)
    #     image = cv2.imdecode(np.frombuffer(decoded_bytes, np.uint8), cv2.IMREAD_COLOR)
    #     cv2.imwrite(f"trt_mask{i}.jpg", image)


