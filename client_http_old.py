# Copyright 2025, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions
# are met:
#  * Redistributions of source code must retain the above copyright
#    notice, this list of conditions and the following disclaimer.
#  * Redistributions in binary form must reproduce the above copyright
#    notice, this list of conditions and the following disclaimer in the
#    documentation and/or other materials provided with the distribution.
#  * Neither the name of NVIDIA CORPORATION nor the names of its
#    contributors may be used to endorse or promote products derived
#    from this software without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS ``AS IS'' AND ANY
# EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR
# PURPOSE ARE DISCLAIMED.  IN NO EVENT SHALL THE COPYRIGHT OWNER OR
# CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL,
# EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO,
# PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR
# PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY
# OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
# (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
import argparse

import numpy as np
import requests
import soundfile as sf
import base64
text = "Hey, everyone! Good afternoon. Welcome to my live stream. Today, I got three really nice cars to show you all, so do come and check them out ya? If you like what you see, do follow our live stream and share it with your family and friends, okay? Thanks a lot, everyone!Hey bros, listen up! The Toyota Vios 1.5A E is a classic and reliable model from Toyota! Got plenty of legroom at the back, perfect for dropping off and picking up kids, daily commutes, and even fitting three people comfortably! The best part? This car's super durable, you can drive it for ten years without any worries! Comes with dual airbags and ABS, safety features that give you peace of mind when travelling with elders and kids! Plus, it’s fuel-efficient, saves you a lot on petrol whether you’re driving in the city or on the highway. The money you save on fuel can go towards many more good meals! Many families choose this as their family car, the reviews are top-notch! If you think it’s a good fit, don't forget to give it a thumbs up! Any questions about the specs or want to compare models, just leave a comment or DM me on WeChat, I’ll give you a detailed one-to-one answer.No more blabbering, let me show you this Toyota Vios 1.5A E directly! It’s a classic 2008 model, blue body that looks great and hides dirt well, perfect for daily errands like picking up kids or grocery shopping without worrying about washing the car. Even though it's over ten years old, Toyota’s reputation for being fuel-efficient and robust is well-known, and maintenance costs are low. Ideal for those on a tight budget or new drivers who need a reliable car to practice with, saving you a ton of money! At this price, it’s practically a steal, many savvy drivers are snapping it up. If you think it’s a good deal, give it a thumbs up, and if you have any specific questions about the car or price, leave a comment or DM me on WeChat, I’ll reply instantly and help you out one-to-one.Look at the top left corner of your screen, you can see the car and its price. We’ve already got the price sorted for you. If you have any questions, just drop them in the comments, we’ll get back to you ASAP. Also, do share this with your friends, can or not? Thanks guys. If you’re interested, click the button on the screen to leave your contact info, and we’ll reach out to you as soon as possible.Lah, bosses, you all see the top left corner of the screen? We already got the price for this car sorted out for you guys, so don't worry.The annual depreciation cost for this car is 11,420, but don't stress, because the COE for this car still has a full 3 years left, until February 2028. This means you can use it worry-free for the next three years without any COE issues. The depreciation cost is reasonable, and you'll save time and money in the coming years.Lah, bros, this Toyota Vios 1.5A E was first registered on 22 February 2008, and it's had more than 6 owners already. Even though it has been transferred many times, this car's value for money is really high. You know how the second-hand car market can be, with all sorts of stuff mixed in. But this car has been transferred multiple times, which shows that its quality and performance are recognized by many. No need to fill forms, no need to wait! Just click on the profile pic, message us on WeChat, come down to check and test drive the car, and our customer service girls will register and contact you. Miss it, you miss out!If anyone has any more questions, just leave them in the comments, we'll do our best to help. "


def get_args():
    parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)

    parser.add_argument(
        "--server-url",
        type=str,
        default="localhost:8000",
        help="Address of the server",
    )

    parser.add_argument(
        "--reference-audio",
        type=str,
        default="../../infer/examples/basic/basic_ref_en.wav",
        help="Path to a single audio file. It can't be specified at the same time with --manifest-dir",
    )

    parser.add_argument(
        "--reference-text",
        type=str,
        default="Some call me nature, others call me mother nature.",
        help="",
    )

    parser.add_argument(
        "--target-text",
        type=str,
        default="I don't really care what you call me. I've been a silent spectator, watching species evolve, empires rise and fall. But always remember, I am mighty and enduring.",
        help="",
    )

    parser.add_argument(
        "--model-name",
        type=str,
        default="f5_tts",
        choices=["f5_tts", "spark_tts"],
        help="triton model_repo module name to request",
    )

    parser.add_argument(
        "--output-audio",
        type=str,
        default="output.wav",
        help="Path to save the output audio",
    )
    parser.add_argument(
        "--speed",
        type=float,
        default=1.0,
        help="speed",
    )
    return parser.parse_args()


def prepare_request(
    samples,
    reference_text,
    target_text,
    sample_rate=24000,
    audio_save_dir: str = "./",
):
    #assert len(samples.shape) == 1, "samples should be 1D"
    #lengths = np.array([[len(samples)]], dtype=np.int32)
    #samples=np.array([[1.0]])
    #samples = samples.reshape(1, -1).astype(np.float32)
    speeds = np.array([[args.speed]], dtype=np.float32)
    speaker = "speaker"
    speed_factor = np.array([[1.0]], dtype=np.float32)
    volume = np.array([[1.0]], dtype=np.int32)
    userRequestId = "111111"
    
    data = {
        "inputs": [
            #{"name": "reference_wav", "shape": samples.shape, "datatype": "FP32", "data": samples.tolist()},
            #{
            #    "name": "reference_wav_len",
            #    "shape": lengths.shape,
            #    "datatype": "INT32",
            #    "data": lengths.tolist(),
            #},
            #{"name": "reference_text", "shape": [1, 1], "datatype": "BYTES", "data": [reference_text]},
            {"name": "text", "shape": [1, 1], "datatype": "BYTES", "data": [target_text]},
            {"name":"speaker", "shape": [1,1],"datatype": "BYTES","data": [speaker]},
            {"name":"speed_factor", "shape": speed_factor.shape,"datatype": "FP32","data": speed_factor.tolist()},
            {"name":"volume", "shape": volume.shape,"datatype": "INT32","data": volume.tolist()},
            {"name":"userRequestId", "shape": [1,1],"datatype": "BYTES","data": [userRequestId]},
        ]
    }

    return data


def load_audio(wav_path, target_sample_rate=24000):
    assert target_sample_rate == 24000, "hard coding in server"
    if isinstance(wav_path, dict):
        samples = wav_path["array"]
        sample_rate = wav_path["sampling_rate"]
    else:
        samples, sample_rate = sf.read(wav_path)
    if sample_rate != target_sample_rate:
        from scipy.signal import resample

        num_samples = int(len(samples) * (target_sample_rate / sample_rate))
        samples = resample(samples, num_samples)
    return samples, target_sample_rate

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


args = get_args()
server_url = args.server_url
if not server_url.startswith(("http://", "https://")):
    server_url = f"http://{server_url}"

url = f"{server_url}/v2/models/{args.model_name}/infer"

#if __name__ == "__main__":
def main():
    #args = get_args()
    #server_url = args.server_url
    #if not server_url.startswith(("http://", "https://")):
    #    server_url = f"http://{server_url}"

    #url = f"{server_url}/v2/models/{args.model_name}/infer"
    #samples, sr = load_audio(args.reference_audio)
    #assert sr == 24000, "sample rate hardcoded in server"

    #samples = np.array(samples, dtype=np.float32)
    #data = prepare_request(samples, args.reference_text, args.target_text)
    
    #split_text = split_english_text(text)
    split_text = [args.target_text]*1
    time_list = []
    for i,txt in enumerate(split_text):
        data = prepare_request(None, None, txt)

        import time
        begin = time.time()
        rsp = requests.post(
            url, headers={"Content-Type": "application/json"}, json=data, verify=False, params={"request_id": "0"}
        )
        t = time.time()-begin
        time_list.append(t)
        # print(rsp.text)
        rsp = rsp.json()
        audio = rsp["outputs"][0]["data"]
        print(audio[0])
        
        audio_data = base64.b64decode(audio[0])  # base64.b64decode(audio))
        with open('output_audio'+str(i)+'.wav','wb') as f:
            f.write(audio_data)
    
        # audio_data = base64.b64decode(output['audio']) 
        #audio = np.array(audio, dtype=np.float32)
        #sf.write("output_audio"+str(i)+".wav", audio, 24000, "PCM_16")

    print(time_list,',')

import threading
threads = []

for i  in range(1):
    thread = threading.Thread(target=main)
    import time
    begin = time.time()
    
    thread.start()
    threads.append(thread)

for thread in threads:
    thread.join()
print('total.time:', time.time()-begin)
