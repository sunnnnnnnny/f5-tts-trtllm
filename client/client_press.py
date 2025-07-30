import requests
import time
import numpy as np
import base64
import json


inputs = {
    "text": "车身侧面线条舒展，隐藏式门把手和车顶行李架的加入，增添了整车的运动感。",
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

def main():
    time_list = []
    for i in range(24):
        # a = time.time()
        res = requests.post(url="http://127.0.0.1:8000/v2/models/f5_tts/infer", json=request_data)
        res = res.json()
        time_list.append(time.time())

    print(time_list,',')

import threading
threads = []

print(time.time())
for i  in range(8):
    thread = threading.Thread(target=main)
    thread.start()
    threads.append(thread)

for thread in threads:
    thread.join()
