import requests
import time
import numpy as np
import base64
import json  
             
import threading
from tqdm import tqdm
import requests
import time  
import base64
import os
import random
import json
from loguru import logger
import time
from threading import Thread
import uuid
            
logger.add('log.log')
data_list = ["欢迎来到潜江三环劲通店的直播间!",
             "今天可真是福利满满的一天，大家别忘了点个小关小注、点个赞，咱们一起把人气拉起来，你们知道吗?",
             "现在的优惠力度可不是一般的大，路过的朋友真的别走开——错过现在，可能就要再等很久了!", "为什么这么说呢?",
             "如果你对东风日产的车型感兴趣，赶紧在公屏上打出来，我们会很快为你发送详细的底价报价单，买车不吃亏，讲的就是这个理儿!",
             "接下来的时间里，我会为大家详细介绍几款热销车型，还会持续讲解各种买车福利。",
             "有任何想了解的车型，直接打在公屏上，我都会一一为大家解答。",
             "刚刚看到有朋友说：“主播，把店里热卖的车型都讲讲吧!",
             "那好，我们这就开始，想要了解哪一款，就把它名字发到公屏上!",
             "各位进来的家人，如果你们想知道更多福利，可以直接点击屏幕上方的头像，私信主播。",
             "不管你在南还是在北，都可以安排。",
             "然后选择你想买的车型，点击“立即预约”今天所有预约的朋友，我们都将优先安排试驾，让你第一时间感受爱车的魅力。",
             "还在等什么?",
             "这么好的机会，不抓紧就真的可惜啦!",
             "老板们欢迎来到我们潜江三环劲通店的直播间。",
             "我是你们的主播，现在给大家带来的是东风日产的热销车型，尤其是这款天籁 二点零升 XL-TLS 悦享版，真的非常受欢迎。",
             "来，各位老板，想知道天籁 二点零升 XL-TLS 悦享版或者东风日产能享受的厂家置换补贴是多少吗?",
             "那就点直播间下面的小风车吧，我会第一时间把厂家置换补贴信息发给你们!",
             "对了，我们的老客户们也有福利哦。",
             "如果你是东风日产的老客户，现在介绍一位新客户来，新客户购买了我们的车型，新老客户双方都能获得买车福利。",
             "这是今天在直播间能享受到的福利，真的不能错过啊。",
             "还没点小关小注的朋友们，左上角点个小关小注，点个赞，非常感谢大家来到我们直播间。",
             "想看哪个车型，想看哪个配置，直接扣在公屏上啊。", "想买哪个车，想要哪个车，直接说，咱直接给你报个价格，对吧?",
             "卖车不报价，买卖不成啊，对不对?",
             "人气旺旺旺不停，直播间里喜盈盈；快来一起凑热闹，好运伴你永不停!",
             "家人们，今天咱们聊聊天籁 二点零升 XL-TLS 悦享版，这款车型真的太有性价比了!"]
data_list = ["还在等什么?",
            "这么好的机会，不抓紧就真的可惜啦!"]

# spk_name_list = ["koiparisa", "mongkolcarcenter", "monotoolofficial", "patrixtrade", "siam","thaigreenagro", "podcast"]
# data_list = ["ยินดีต้อนรับสู่ห้องสตรีมสดอย่างเป็นทางการของเรา บอสใหม่! กดปุ่มติดตามที่มุมซ้ายบน เพื่อไม่ให้พลาดทุกการรับชม"] # 各位新进来的老板们，欢迎来到咱们的官方直播间，左上角点点关注，点关注不迷路。
   

def call_tts(text: str = '', speaker: str = 'nc_4100_v3', file_name: str = 'test.mp3'):
    sid = str(threading.get_ident()) + str(uuid.uuid1())
    
    # time.sleep(random.random())
    time1 = time.time()
    inputs = {
        "text": text,
        "speaker": speaker,
        "speed_factor": 1.0,
        "volume": 0,
        "audio_type":"mp3",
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
    a = time.time()
    # url = "http://aiplatform-gn.inneryiche.com/v2/models/f5_tts/infer"
    url = "http://localhost:8000/v2/models/f5_tts/versions/1/infer"
    response = requests.post(url=url, json=request_data)
    print(time.time() - time1)

    if response.status_code == 200:
        response = response.json()
        logger.info(f'sid -> {sid}: call success')
        output = response["outputs"][0]['data'][0]
        audio_data = base64.b64decode(output)  # base64.b64decode(audio))
        with open(str(time1)+file_name,'wb') as f:
            f.write(audio_data)
        return output  # output['subtitles']
    else:
        # print(f'call failed: {response.status_code}')
        logger.error(f'sid -> {sid}: call failed -> {response.status_code}    {response.text}')
        # print(response.text)
        return ''


if __name__ == '__main__':
    # for j in tqdm(range(1)):
    #     t_list = list()
    #     for i in range(1):
    #         t = Thread(target=call_tts)
    #         t.start()
    #         t_list.append(t)

    #     for tt in t_list:
    #         t.join()
    spk_name_list = ["nc_4100_v3"]
    for spk in spk_name_list:
        call_tts(text=data_list[0], speaker=spk, file_name=f'test_{spk}.mp3')