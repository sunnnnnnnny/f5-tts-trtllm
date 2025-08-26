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
    for i in range(10):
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


