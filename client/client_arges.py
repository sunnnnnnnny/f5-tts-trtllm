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
data_list = ["欢迎来到潜江三环劲通店的直播间!",]


def call_tts(orig_text: str = '', text: str = '', speaker: str = 'nc_4100_v3', file_name: str = 'test.mp3'):
    t = random.choice(data_list)
    # t = "先帝创业未半而中道崩殂，今天下三分，益州疲弊，此诚危急存亡之秋也。然侍卫之臣不懈于内，忠志之士忘身于外者，盖追先帝之殊遇，欲报之于陛下也。诚宜开张圣听，以光先帝遗德，恢弘志士之气，不宜妄自菲薄，引喻失义，以塞忠谏之路也。宫中府中，俱为一体，陟罚臧否，不宜异同。若有作奸犯科及为忠善者，宜付有司论其刑赏，以昭陛下平明之理，不宜偏私，使内外异法也。侍中、侍郎郭攸之、费祎、董允等，此皆良实，志虑忠纯，是以先帝简拔以遗陛下。愚以为宫中之事，事无大小，悉以咨之，然后施行，必能裨补阙漏，有所广益。将军向宠，性行淑均，晓畅军事，试用于昔日，先帝称之曰能，是以众议举宠为督。愚以为营中之事，悉以咨之，必能使行阵和睦，优劣得所。亲贤臣，远小人，此先汉所以兴隆也；亲小人，远贤臣，此后汉所以倾颓也。先帝在时，每与臣论此事，未尝不叹息痛恨于桓、灵也。侍中、尚书、长史、参军，此悉贞良死节之臣，愿陛下亲之信之，则汉室之隆，可计日而待也。臣本布衣，躬耕于南阳，苟全性命于乱世，不求闻达于诸侯。先帝不以臣卑鄙，猥自枉屈，三顾臣于草庐之中，咨臣以当世之事，由是感激，遂许先帝以驱驰。后值倾覆，受任于败军之际，奉命于危难之间，尔来二十有一年矣。先帝知臣谨慎，故临崩寄臣以大事也。受命以来，夙夜忧叹，恐托付不效，以伤先帝之明，故五月渡泸，深入不毛。今南方已定，兵甲已足，当奖率三军，北定中原，庶竭驽钝，攘除奸凶，兴复汉室，还于旧都。此臣所以报先帝而忠陛下之职分也。至于斟酌损益，进尽忠言，则攸之、祎、允之任也。愿陛下托臣以讨贼兴复之效，不效，则治臣之罪，以告先帝之灵。若无兴德之言，则责攸之、祎、允等之慢，以彰其咎；陛下亦宜自谋，以咨诹善道，察纳雅言，深追先帝遗诏。臣不胜受恩感激。今当远离，临表涕零，不知所言。"
    # t = "还在等什么?"
    # t = "这么好的机会，不抓紧就真的可惜啦!"
    # url = "http://0.0.0.0:50005/call_ch_tts_jiasu"
    url = "http://aiplatform-gn.inneryiche.com/call_ch_tts_jiasu"

    sid = str(threading.get_ident()) + str(uuid.uuid1())
    input_data = {
        "appId": "7cd31695-8ada-48e4-bbec-c4e00848b495",
        "userId": "11",
        "userRequestId": sid,
        "version": "nc_yc_tts_v3",
        "data": {
            "Input": {
                "orig_text": t,
                "text": t,
                "text_lang": "zh",
                "volume": 0,  # 0    volume   -5  -  10
                "speed_factor": 1.0,  # 1.0   speed_factor: 0.5  - 1.5
                "speaker": speaker
            }
        }
    }
    # print(input_data)
    # time.sleep(random.random())
    time1 = time.time()
    data = json.dumps(input_data)
    response = requests.post(url=url, data=data)
    print(time.time() - time1)

    if response.status_code == 200:
        response = response.json()
        if response['code'] == 0:
            # print('call success')
            logger.info(f'sid -> {sid}: call success')
            output = response["data"]["Audio"]
            # print('---------------------')
            audio_data = base64.b64decode(output['audio'])  # base64.b64decode(audio))
            with open(str(time1)+file_name,'wb') as f:
                f.write(audio_data)
            return output['audio']  # output['subtitles']
        else:
            # print(f'sid -> {sid}: got a bad code! ——> {response}')
            logger.error(f'sid -> {sid}: got a bad code! —> {response}')
            return ''
    else:
        # print(f'call failed: {response.status_code}')
        logger.error(f'sid -> {sid}: call failed -> {response.status_code}    {response.text}')
        # print(response.text)
        return ''


if __name__ == '__main__':
    for j in tqdm(range(1)):
        t_list = list()
        for i in range(8):
            t = Thread(target=call_tts)
            t.start()
            t_list.append(t)

        for tt in t_list:
            t.join()