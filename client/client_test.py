import requests
import json
import base64
import re
from text_segmentation_method import split_big_text,splits,get_method as get_seg_method


punctuation = set(['!', '?', '…', ',', '.', '-'," "])
def replace_consecutive_punctuation(text):
    punctuations = ''.join(re.escape(p) for p in punctuation)
    pattern = f'([{punctuations}])([{punctuations}])+'
    result = re.sub(pattern, r'\1', text)
    return result

def filter_text(texts):
    _text=[]
    if all(text in [None, " ", "\n",""] for text in texts):
        raise ValueError("请输入有效文本")
    for text in texts:
        if text in  [None, " ", ""]:
            pass
        else:
            _text.append(text)
    return _text


def merge_short_text_in_array(texts:str, threshold:int) -> list:
    if (len(texts)) < 2:
        return texts
    result = []
    text = ""
    for ele in texts:
        text += ele
        if len(text) >= threshold:
            result.append(text)
            text = ""
    if (len(text) > 0):
        if len(result) == 0:
            result.append(text)
        else:
            result[len(result) - 1] += text
    return result

def pre_seg_text(text:str):
        text = text.strip("\n")
        if len(text) == 0:
            return []

        seg_method = get_seg_method('cut3')
        text = seg_method(text)

        while "\n\n" in text:
            text = text.replace("\n\n", "\n")

        _texts = text.split("\n")
        _texts = filter_text(_texts)
        _texts = merge_short_text_in_array(_texts, 5)
        texts = []
        for text in _texts:
            # 解决输入目标文本的空行导致报错的问题
            if (len(text.strip()) == 0):
               continue
            if not re.sub("\W+", "", text):       
                # 检测一下，如果是纯符号，就跳过。
                continue
            if (text[-1] not in splits): text += "。"
            
            # 解决句子过长导致Bert报错的问题
            if (len(text) > 510):
                texts.extend(split_big_text(text))
            else:
                texts.append(text)
            
        return texts

def text_split(text:str):
    text = replace_consecutive_punctuation(text)
    texts = pre_seg_text(text)
    return texts


import re


def split_english_text(text):
    pattern = r'([.?!]\s)'
    parts = re.split(pattern, text)
    sentences = []
    current_sentence = ""
    for i in range(len(parts)):
        if i % 2 == 0:
            current_sentence += parts[i]
        else:
            current_sentence += parts[i]
            words = current_sentence.strip().split()
            if len(words) < 5:
                continue
            else:
                sentences.append(current_sentence)
                current_sentence = ""
    if current_sentence:
        sentences.append(current_sentence)
    return sentences


def tts_replace(text,extra_info=None,ark_mode='prod',data_type = "self_developed_tts"):
    header = {
        "Token": "3727f517a75b431b8fe502c6e2f96430"
    }

    if extra_info is None:
        extra_info = []
    if ark_mode == 'prod':
        host = "http://aiplatform-pbs.inneryiche.com/arges/taskflow/infer"   # 生产环境
    else:
        host = "http://aiplatform-gn-uat.inneryiche.com/arges/taskflow/infer"  # 预发环境

    input_data = {
        "appId": "fbdd0248-ad1b-4041-a777-95960c02641d",
        "userId": "IN0016",
        "userRequestId": "222",
        "data": {
            "info": {
                "org_txt": text,
                "type": data_type,  # 3d_car_tts  self_developed_tts
                "extra_info": extra_info
            }
        }
    }
    result = text
    
    try:
        response = requests.post(host, json=input_data, headers=header).json()

        if response["code"] == 0:
            response_dict_data = response['data']
            new_text = response_dict_data['info_res']['result']
            if new_text:
                result = new_text
    except Exception as e:
        print("error")

    return result

def call_tts(orig_text:str,text:str,speaker:str,file_name:str):
    # url = "http://10.168.19.27:9990/call_ch_tts_ark"
    url ="http://aiplatform-gn.inneryiche.com/call_ch_tts_jiasu"
    # url = 'http://aiplatform-gn.inneryiche.com/call_ch_tts'
    input_data = {
        "appId":"7cd31695-8ada-48e4-bbec-c4e00848b495",
        "userId":"11",
        "userRequestId":"11", 
        "version":"singapore_tts_v1",
        "data":{
            "Input":{
                "orig_text":orig_text,
                "text": text,
                "text_lang":"zh",
                "volume":0,
                "speed_factor": 1.0,
                "speaker":speaker
            }
        }
    }
    import time
    time1 = time.time()
    response = requests.post(url, json=input_data).json()
    print(time.time()-time1)
    # if response["code"] != 0:
    #     print('error')
    #     return
    # else:
    print('call success')
    output = response["data"]["Audio"]
    # print('response',response)
    print('---------------------')
    audio_data = base64.b64decode(output['audio'])  # base64.b64decode(audio))
    with open('/sharedir/nlp/workspace/guohu/project/tts_server/f5-tts-trtllm/client/output/output_ch/'+file_name,'wb') as f:
        f.write(audio_data)
    return output['audio']# ,output['subtitles']

import pandas as pd 
if __name__ == '__main__':

    
    # speakers = ["nc_4100_v3","nc_6546_v3","nc_5118_v3","nc_4176_v3","nc_4106_v3","nc_4164_v3","nc_yunxia_v3","nc_yunxi_v3","nc_xiaoyi_v3","nc_xiaoxiao_v3","nc_yunjian_v3","nc_yunyang_v3"]
    speakers = [
        "nc_4100_v3","nc_6546_v3","nc_5118_v3","nc_4176_v3","nc_4106_v3","nc_4164_v3","nc_yunxia_v3","nc_yunxi_v3","nc_xiaoyi_v3","nc_xiaoxiao_v3","nc_yunjian_v3","nc_yunyang_v3",
        "nc_5_v3","nc_111_v3","nc_4146_v3","nc_4148_v3","nc_4149_v3","nc_4156_v3","nc_4189_v3","nc_4192_v3","nc_4193_v3",
        "nc_4195_v3","nc_4196_v3","nc_4197_v3","nc_4206_v3","nc_4277_v3","nc_4278_v3",
    ]
    speakers = [ "nc_4100_v3","nc_6546_v3","nc_5118_v3"]
    dataframe = pd.read_csv('/sharedir/nlp/workspace/guohu/real_live_data/duanshipin_dataset/test.csv', sep='\t')
    for j in range(len(speakers)):
        for i ,value in dataframe.iterrows():
            if i >0 :break
            text = tts_replace(text=value['text'],extra_info=None,ark_mode='prod',data_type = "universal_tts")
            texts = text_split(text)
            for m in range(len(texts)):
                output = call_tts(orig_text =texts[m],text=texts[m],speaker=speakers[j],file_name=speakers[j]+"_"+str(i+1)+"-"+str(m+1)+'.mp3')
                
