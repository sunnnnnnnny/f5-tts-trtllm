import boto3


class S3ClientOperation:

    def __init__(self, bucket_name, username, access_key, secret_key, endpoint):
        self.username = username
        self.bucket_name = bucket_name
        self.access_key = access_key
        self.secret_key = secret_key
        self.endpoint = endpoint
        self.connect()

    def connect(self):
        self.s3 = boto3.client('s3', aws_access_key_id=self.access_key, aws_secret_access_key=self.secret_key,
                               endpoint_url=self.endpoint)

    def put_file(self, file, filename, content_type):
        self.s3.put_object(
            Bucket=self.bucket_name,
            Body=file,
            Key=filename,
            ContentType=content_type
        )
        # 生成长久链接
        url = self.generate_url(filename)
        return url

    def generate_url(self, key):
        url = self.s3.generate_presigned_url(
            ClientMethod='get_object',
            Params={'Bucket': self.bucket_name, 'Key': key},
            ExpiresIn=None
        )
        url = url.split('?')[0]
        return url

    def close(self):
        self.s3.close()


def get_s3_client():
    u = S3ClientOperation('bucket-495366354908483130', 'creator_platform', '2LXCU3KWLGYEX5GJ37BY',
                          'cIFBvAE9ceAYD9yjyn8cOyTdJ9ljbdX6KszSem8C', 'https://s3-yc-yz.bitautotech.com')
    return u
import base64
import requests
def tts_v3(text):
    header = {"Token": "ae15bfd45069400c86d8f5571c521728"}
    inputs = {
        "text": text,
        "speed_factor": 1,
        "speaker":'DJI_female',
    }
    url = "http://aiplatform-gn-uat.inneryiche.com/arges/taskflow/infer"
    input_data = {
        "appId": "7cd31695-8ada-48e4-bbec-c4e00848b495",
        "userId": "IN0001",
        "userRequestId": "222",
        "version": "cosyvoice_v2",
        "data": {
            "Input": inputs,
        }
    }

    for i in range(1):
        response = requests.post(url, json=input_data, headers=header).json()
        if response["code"] != 0:
            return
        else:
            output = response["data"]["Audio"]
            return output['audio'],"222"



import os

if __name__ == "__main__":

    u = get_s3_client()
    audio_str,userRequestId = tts_v3('你好，我是秦始皇。')

    encoded_wav_bytes  = audio_str.encode('utf-8')
    decoded_wav = base64.b64decode(encoded_wav_bytes)
    c = u.put_file(decoded_wav, f'1030_cosyvoice_log_test/' + userRequestId + '.mp3', 'audio/mpeg')
    print(c)

