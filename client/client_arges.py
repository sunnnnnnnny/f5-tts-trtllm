import base64
import requests
import json
import time
import cv2
import numpy as np

header = {"Token": "cc91ce4391de4fa7a66459fe3092e59e"}

def get_image(inPath):
    img_base64 = None
    try:
        image = cv2.imread(inPath)
        _, buffer = cv2.imencode('.jpg', image)
        img_base64 = base64.b64encode(buffer).decode('utf-8')
    except Exception as ee:
        print('get_image, error: ', ee)
    return img_base64

def get_control_image():
    path = ['/sd_models/controlnet/image/pac_canny_512x512.png',
             '/sd_models/controlnet/image/pac_pose_512x512.png']
    ret = []
    for i in path:
        ret.append(get_image(i))
    return ret

def get_input_image(images):
    ret = []
    if images is not None:
        for i in images:
            ret.append(get_image(i))
    return ret

def client_infer(batch_count):
    url = "http://aiplatform-gn-uat.inneryiche.com/arges/taskflow/infer"
    # url = "http://127.0.0.1:3000/arges/taskflow/infer"
    # url="http://aiplatform-gn-uat.inneryiche.com/sfast_server/sdv1_5_infer"
    # input_image = get_input_image(['gen_image.png','gen_image.png','gen_image.png'])    
    input_data = {
        "appId": "321fa160-8455-480e-b1fc-c9135fae6fe3",
        "version": "kolors_t2i",
        "userId": "IN0010",
        "userRequestId": "222",
        "data": {
            "INPUT": {
                "uuid": str(int(time.time() * 1000)),
                # "prompt": "best quality, realistic, unreal engine, 4K, a beautiful girl",
                "prompt": "活泼的女孩，杰出画作，质量最佳 ，超高分辨率，超现实 ，日式动漫风格插图，构图精美，完美特征，活泼的女孩，完美五官，粉色的双马尾，花朵头饰，吊带花边连衣裙，丰富梦幻的细节",
                "negative-prompt": None,
                "height": 1024,
                "width": 512,
                "steps": 10,
                "batch-count": 4,
                "lora-scale": None, #[0.5, 0.8],
                "lora-name": None, #['SD15-Megaphone-LoRA', 'sd-1-5-pokemon-lora'],
                "scheduler": "EulerAncestralDiscreteScheduler",
                "seed": 0,
                "input-image": None,#input_image,
                "controlnet-name": None, #['sd-controlnet-canny', 'sd-controlnet-openpose'],
                "controlnet-image": None,
                "controlnet-scale": None, # [0.5, 0.6],
            }
        }
    }
    
    s_time = time.time()
    response = requests.post(url, json=input_data, headers=header).json()


    print(time.time() - s_time)
    print(response['message'])
    #import pdb 
    #pdb.set_trace()
    if response["code"] != 0:
        print("request fail !!!")
        print(response.keys())
        print(response)
    else:
        output = response["data"]["OUTPUT"]
        print(output['message'])
        for i, mask in enumerate(output['mask_output']):
            decoded_bytes = base64.b64decode(mask)
            image = cv2.imdecode(np.frombuffer(decoded_bytes, np.uint8), cv2.IMREAD_COLOR)
            cv2.imwrite(f"trt_mask{i}.jpg", image)
            # from sfast.utils.term_image import print_image
            # from PIL import Image
            # image = Image.fromarray(image)
            #print_image(Image.fromarray(np.uint8(image)), max_width=40)


if __name__ == '__main__':
    client_infer(1)
