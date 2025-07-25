import requests
import time
import cv2
import numpy as np
import base64
import json


def get_image(inPath):
    img_base64 = None
    try:
        image = cv2.imread(inPath)
        _, buffer = cv2.imencode('.jpg', image)
        img_base64 = base64.b64encode(buffer).decode('utf-8')
    except Exception as ee:
        print('get_image, error: ', ee)
    return img_base64

if __name__ == "__main__":
    inputs = {
        "uuid": str(int(time.time() * 1000)),
        "prompt": "一张瓢虫的照片，微距，变焦，高质量，电影，拿着一个牌子，写着‘易车’",
        "negative-prompt": None,
        "height": 1024,
        "width": 1024,
        "steps": 50,
        "batch-count": 1,
        # "lora-scale": [0.5],
        # "lora-name": ['SD15-Megaphone-LoRA'],
        "scheduler": "EulerDiscreteScheduler",
        "seed": 0,
        # "mask-image": get_image("./data/images/mask.png"),
        # "input-image": [get_image("./data/images/image.png")],
        # "controlnet-name": ['sd-controlnet-canny'],
        # "controlnet-image": [get_image("./data/images/bird_canny.png")],
        # "controlnet-scale": [1.0],
        "extra_call_kwargs":{'guidance_scale':5.0},
    }
    request_data = {
        "inputs": [
            {
                "name": "INPUT",
                "shape": [1,1],
                "datatype": "BYTES",
                "data": [json.dumps(inputs, ensure_ascii=False)]
            },
        ],
        "outputs": [{"name": "OUTPUT"}]
    }
    import time
    a = time.time()
    # res = requests.post(url="http://localhost:8000/v2/models/pipeline/versions/1/infer",json=request_data)
    res = requests.post(url="http://aiplatform-gn-uat.inneryiche.com/sfast_server/kolors_infer",json=request_data)
    print(time.time() - a )

    res = res.json()
    # import pdb;pdb.set_trace()
    output = json.loads(res["outputs"][0]['data'][0])
    print(output["message"])
    for i, mask in enumerate(output['mask_output']):
        decoded_bytes = base64.b64decode(mask)
        image = cv2.imdecode(np.frombuffer(decoded_bytes, np.uint8), cv2.IMREAD_COLOR)
        cv2.imwrite(f"trt_mask{i}.jpg", image)


