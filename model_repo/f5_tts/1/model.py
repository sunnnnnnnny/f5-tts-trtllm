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
import json
import os
import time
import jieba
import torch
import torch.nn.functional as F
import torchaudio
import triton_python_backend_utils as pb_utils
from f5_tts_trtllm import F5TTS
from pypinyin import Style, lazy_pinyin
from torch.nn.utils.rnn import pad_sequence
from torch.utils.dlpack import from_dlpack, to_dlpack
import soundfile as sf
import numpy as np
from pydub import AudioSegment, silence
import traceback
import signal
import re
import sys
import io
import base64
from pydub import AudioSegment
import ffmpeg
import multiprocessing
import requests
from io import BytesIO

def get_tokenizer(vocab_file_path: str):
    """
    tokenizer   - "pinyin" do g2p for only chinese characters, need .txt vocab_file
                - "char" for char-wise tokenizer, need .txt vocab_file
                - "byte" for utf-8 tokenizer
                - "custom" if you're directly passing in a path to the vocab.txt you want to use
    vocab_size  - if use "pinyin", all available pinyin types, common alphabets (also those with accent) and symbols
                - if use "char", derived from unfiltered character & symbol counts of custom dataset
                - if use "byte", set to 256 (unicode byte range)
    """
    with open(vocab_file_path, "r", encoding="utf-8") as f:
        vocab_char_map = {}
        for i, char in enumerate(f):
            vocab_char_map[char[:-1]] = i
    vocab_size = len(vocab_char_map)
    return vocab_char_map, vocab_size


def convert_char_to_pinyin(reference_target_texts_list, polyphone=True):
    # if jieba.dt.initialized is False:
    #     jieba.default_logger.setLevel(50)  # CRITICAL
    #     jieba.initialize()

    final_reference_target_texts_list = []
    custom_trans = str.maketrans(
        {";": ",", "“": '"', "”": '"', "‘": "'", "’": "'"}
    )  # add custom trans here, to address oov

    def is_chinese(c):
        return "\u3100" <= c <= "\u9fff"  # common chinese characters

    for text in reference_target_texts_list:
        char_list = []
        text = text.translate(custom_trans)
        for seg in jieba.cut(text):
            seg_byte_len = len(bytes(seg, "UTF-8"))
            if seg_byte_len == len(seg):  # if pure alphabets and symbols
                if char_list and seg_byte_len > 1 and char_list[-1] not in " :'\"":
                    char_list.append(" ")
                char_list.extend(seg)
            elif polyphone and seg_byte_len == 3 * len(seg):  # if pure east asian characters
                seg_ = lazy_pinyin(seg, style=Style.TONE3, tone_sandhi=True)
                for i, c in enumerate(seg):
                    if is_chinese(c):
                        char_list.append(" ")
                    char_list.append(seg_[i])
            else:  # if mixed characters, alphabets and symbols
                for c in seg:
                    if ord(c) < 256:
                        char_list.extend(c)
                    elif is_chinese(c):
                        char_list.append(" ")
                        char_list.extend(lazy_pinyin(c, style=Style.TONE3, tone_sandhi=True))
                    else:
                        char_list.append(c)
        final_reference_target_texts_list.append(char_list)

    return final_reference_target_texts_list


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


def list_str_to_idx(
    text: list[str] | list[list[str]],
    vocab_char_map: dict[str, int],  # {char: idx}
    padding_value=-1,
):  # noqa: F722
    list_idx_tensors = [torch.tensor([vocab_char_map.get(c, 0) for c in t]) for t in text]  # pinyin or char style
    return list_idx_tensors

# 预处理
def has_two_or_more_uppercase(text):
    count = 0
    for char in text:
        if char.isupper():  # 判断是否为大写字母（A-Z）
            count += 1
            if count >= 2:  # 提前终止循环，优化性能
                return True
    return count >= 2  # 处理遍历完所有字符后才达到2的情况

# 后处理逻辑
def audio_postprocess(audio,sr:int=32000,batch_index_list:list=None,
                        speed_factor:float=1.0,
                        fragment_interval:float=0.2
                        ):
    if not isinstance(audio, np.ndarray):
        audio = np.array(audio)
    # print('speed_factor',speed_factor)
    try:
        if speed_factor != 1.0:
            # 创建零填充波形
            zero_wav = np.zeros(int(sr * fragment_interval), dtype=np.float32)

            # 拼接音频和零填充
            audio = np.concatenate([audio, zero_wav], axis=0)
            audio = speed_change(audio, speed=speed_factor, sr=int(sr))
    except Exception as e:
        print(f"Failed to change speed of audio: \n{e}")

    return sr,audio


def speed_change(input_audio:np.ndarray, speed:float, sr:int):

    # 检查输入音频的维度
    if input_audio.ndim == 1:
        channels = 1
    else:
        channels = input_audio.shape[1]  # 多声道音频

    # 将 NumPy 数组转换为原始 PCM 流
    raw_audio = input_audio.astype(np.float32).tobytes()

    # 设置 ffmpeg 输入流
    input_stream = ffmpeg.input('pipe:', format='f32le', acodec='pcm_f32le', ar=str(sr), ac=1)


    # 变速处理
    output_stream = input_stream.filter('atempo', str(speed))

    # 输出流到管道
    out, _ = (
        output_stream.output('pipe:', format='f32le', acodec='pcm_f32le')
        .run(input=raw_audio, capture_stdout=True, capture_stderr=True)
    )
    # 将输出数据转换回 NumPy 数组
    processed_audio = np.frombuffer(out, dtype=np.float32)

    # 重塑数组以匹配原始声道数
    if channels > 1:
        processed_audio = processed_audio.reshape((-1, channels))

    return processed_audio




def convert_wav_bytes_to_mp3_bytes(wav_bytes, sample_rate=16000, bitrate="32k", volume=0):
    """
    将字节类型的WAV数据转换为字节类型的MP3数据
    :param wav_bytes: WAV音频的字节数据
    :return: MP3音频的字节数据
    """
    # 从WAV字节数据创建AudioSegment对象
    audio = AudioSegment.from_wav(io.BytesIO(wav_bytes))
    audio = audio + volume
    # 重新采样至指定的采样率（如果需要）
    if audio.frame_rate != sample_rate:
        audio = audio.set_frame_rate(sample_rate)
    # 创建一个BytesIO对象用于保存MP3数据
    mp3_buffer = io.BytesIO()
    # 导出到BytesIO对象
    audio.export(mp3_buffer, format="mp3", bitrate=bitrate)
    # 获取MP3的字节数据并重置缓冲区的位置以便重新读取
    mp3_bytes = mp3_buffer.getvalue()
    mp3_buffer.seek(0)
    return mp3_bytes

def pack_raw(io_buffer: BytesIO, data: np.ndarray, rate: int):
    io_buffer.write(data.tobytes())
    return io_buffer

def pack_wav(io_buffer: BytesIO, data: np.ndarray, rate: int):
    io_buffer = BytesIO()
    sf.write(io_buffer, data, rate, format='wav')
    return io_buffer

def pack_audio(io_buffer: BytesIO, data: np.ndarray, rate: int, media_type: str):
    if media_type == "wav":
        io_buffer = pack_wav(io_buffer, data, rate)
    else:
        io_buffer = pack_raw(io_buffer, data, rate)
    io_buffer.seek(0)
    return io_buffer

def chunk_text(text, max_chars=135):
    """
    Splits the input text into chunks, each with a maximum number of characters.
    """
    chunks = []
    current_chunk = ""
    # Split the text into sentences based on punctuation followed by whitespace
    sentences = re.split(r"(?<=[;:,.!?])\s+|(?<=[；：，。！？])", text)

    for sentence in sentences:
        if len(current_chunk.encode("utf-8")) + len(sentence.encode("utf-8")) <= max_chars:
            current_chunk += sentence + " " if sentence and len(sentence[-1].encode("utf-8")) == 1 else sentence
        else:
            if current_chunk:
                chunks.append(current_chunk.strip())
            current_chunk = sentence + " " if sentence and len(sentence[-1].encode("utf-8")) == 1 else sentence

    if current_chunk:
        chunks.append(current_chunk.strip())

    return chunks

class TritonPythonModel:
    def initialize(self, args):
        self.use_perf = True
        self.device = torch.device("cuda")
        self.target_audio_sample_rate = 24000
        self.target_rms = 0.15  # target rms for audio
        self.n_fft = 1024
        self.win_length = 1024
        self.hop_length = 256
        self.n_mel_channels = 100
        self.max_mel_len = 3000
        self.head_dim = 64

        parameters = json.loads(args["model_config"])["parameters"]
        for key, value in parameters.items():
            parameters[key] = value["string_value"]

        self.vocab_char_map, self.vocab_size = get_tokenizer(parameters["vocab_file"])
        self.reference_sample_rate = int(parameters["reference_audio_sample_rate"])
        self.resampler = torchaudio.transforms.Resample(self.reference_sample_rate, self.target_audio_sample_rate)

        self.tllm_model_dir = parameters["tllm_model_dir"]
        config_file = os.path.join(self.tllm_model_dir, "config.json")
        with open(config_file) as f:
            config = json.load(f)
        self.model = F5TTS(
            config,
            debug_mode=False,
            tllm_model_dir=self.tllm_model_dir,
            model_path=parameters["model_path"],
            vocab_size=self.vocab_size,
        )

        self.vocoder = parameters["vocoder"]
        assert self.vocoder in ["vocos", "bigvgan"]
        if self.vocoder == "vocos":
            self.mel_stft = torchaudio.transforms.MelSpectrogram(
                sample_rate=self.target_audio_sample_rate,
                n_fft=self.n_fft,
                win_length=self.win_length,
                hop_length=self.hop_length,
                n_mels=self.n_mel_channels,
                power=1,
                center=True,
                normalized=False,
                norm=None,
            ).to(self.device)
            self.compute_mel_fn = self.get_vocos_mel_spectrogram
        elif self.vocoder == "bigvgan":
            self.compute_mel_fn = self.get_bigvgan_mel_spectrogram
		
        self.path = parameters["wav_path"]
        mapping = {
            # 0530版本
            "baidu_4100_1-2.wav":"nc_4100_v3",
            "baidu_6546_290-4.wav":"nc_6546_v3",
            "baidu_5118_177-0.wav":"nc_5118_v3",
            "baidu_4176_391-2.wav":"nc_4176_v3",
            "baidu_4106_83-2.wav":"nc_4106_v3",
            "baidu_4164_284-3.wav":"nc_4164_v3",
            "Yunxia_2101.mp3_0000800960_0000966720.wav":"nc_yunxia_v3",
            "Yunxi_1781.mp3_0000000000_0000129600.wav":"nc_yunxi_v3",
            "Xiaoyi_627.mp3_0001266880_0001406080.wav":"nc_xiaoyi_v3",
            "Xiaoxiao_345.mp3_0001014400_0001155200.wav":"nc_xiaoxiao_v3",
            "Yunjian_1089.mp3_0000130560_0000299840.wav":"nc_yunjian_v3",
            "Yunyang_2533.mp3_0000988160_0001149120.wav":"nc_yunyang_v3",

            # 0710版本
            "baidu_5_212-3.wav"   : "nc_5_v3",
            "baidu_111_192-1.wav" : "nc_111_v3",
            "baidu_4146_558-1.wav": "nc_4146_v3",
            "baidu_4148_370-1.wav": "nc_4148_v3",
            "baidu_4149_371-3.wav": "nc_4149_v3",
            "baidu_4156_226-5.wav": "nc_4156_v3",
            "baidu_4189_152-6.wav": "nc_4189_v3",
            "baidu_4192_406-5.wav": "nc_4192_v3",
            "baidu_4193_456-9.wav": "nc_4193_v3",
            "baidu_4195_149-2.wav": "nc_4195_v3",
            "baidu_4196_445-6.wav": "nc_4196_v3",
            "baidu_4197_329-1.wav": "nc_4197_v3",
            "baidu_4206_42-4.wav" : "nc_4206_v3",
            "baidu_4277_458-4.wav": "nc_4277_v3",
            "baidu_4278_538-2.wav": "nc_4278_v3",
            "nc_0804_2_24.wav":"nc_dujia_2_v3",
            "nc_0804_4_32.wav":"nc_dujia_4_v3",
            "nc_0804_6_115.wav":"nc_dujia_6_v3",
            "nc_0804_1_19.wav":"nc_dujia_1_v3",

            # 0821版本 数字人
            "nc_xuange_v3.wav":"nc_xuange_v3",
            "nc_jinchen_v3.wav":"nc_jinchen_v3",
            "nc_tangli_v3.wav":"nc_tangli_v3",
            "nc_longyue_v3.wav":"nc_longyue_v3",
            "nc_nuoer_v3.wav":"nc_nuoer_v3",
            "nc_ningmeng_v3.wav":"nc_ningmeng_v3",
            "nc_tianrui_v3.wav":"nc_tianrui_v3",
            "nc_zhenxi_v3.wav":"nc_zhenxi_v3",
            "nc_chaochao_v3.wav":"nc_chaochao_v3",
            "nc_pengpeng_v3.wav":"nc_pengpeng_v3",
        }
        self.prompt_mapping = {
            # 0530版本
            "nc_4100_v3":"七速双离合变速器不仅平顺，还提升了燃油经济性。",        
            "nc_6546_v3":"这种设计不仅拉长了车身比例，还使整车看起来更加动感。",        
            "nc_5118_v3":"比亚迪海豚采用海洋美学设计理念，整体造型时尚动感。",        
            "nc_4176_v3":"其前脸部分配备了双层进气格删和黑色中网，大灯与格删相融合，拉伸了横向视觉效果。",        
            "nc_4106_v3":"大灯组采用了奔驰最新的家族式设计风格，内部配备了双L型的日间行车灯，具有极高的辨识度。",        
            "nc_4164_v3":"车身侧面线条舒展，隐藏式门把手和车顶行李架的加入，增添了整车的运动感。",        
            "nc_yunxia_v3":"特斯拉也提醒，使用过程中，驾驶员要时刻留意路况。",        
            "nc_yunxi_v3":"阿维塔这波操作太狠了，直接突袭欧洲豪车圈。",        
            "nc_xiaoyi_v3":"无论是城市通勤还是短途旅行，都能轻松应对。",        
            "nc_xiaoxiao_v3":"填充物厚实柔软提供了极佳的支撑与舒适度。",        
            "nc_yunjian_v3":"美股三大指数集体跳水，特斯拉股价更是一泻千里。",        
            "nc_yunyang_v3":"曾经的魏小理格局已然改变，未来一直坚持的换电模式。", 

            # 0710版本
            "nc_5_v3":"前排座椅具备十二向电动调节、加热、通风和按摩功能，为乘客带来极致的舒适体验。",
            "nc_111_v3":"动力系统搭载前后双电机智能四驱系统，实现五秒级零百加速能力。",
            "nc_4146_v3": "新车提供了奶咖白、琉璃红、风暴灰、极光绿共四款车漆颜色选择。",
            "nc_4148_v3":"作为两百一十二品牌焕新后的首款产品，它标志着一个新时代的开始。",
            "nc_4149_v3":"这是影豹系列中的智能混动版本，搭载了先进的混合动力系统。",
            "nc_4156_v3":"十六扬声器的音响系统，十五点四英寸大屏，加上舒适座椅和氛围灯，让每次出行都成享受。",
            "nc_4189_v3":"备胎外挂的设计不仅方便了更换轮胎，更增添了一份越野的气息。",
            "nc_4192_v3":"车内空间宽敞，座椅材质高档且支持多项调节功能，为驾乘者提供了舒适的乘坐体验。",
            "nc_4193_v3":"无论是前排还是后排乘客都能享受到充裕的乘坐空间。",
            "nc_4195_v3":"采用了蔚来家族式的设计语言，具有宽肩设计和紧致有力的双腰线。",
            "nc_4196_v3":"它搭载的发动机动力充沛，加速平顺，足以应对日常出行的各种需求。",
            "nc_4197_v3":"车头整体呈现出前卫且个性的风格，具有显著的运动气息。",
            "nc_4206_v3":"内部空间宽敞，后备箱容积大，满足日常使用需求。",
            "nc_4277_v3":"四驱系统提供了更好的操控性和通过性，适合追求驾驶乐趣和复杂路况应对能力的消费者。",
            "nc_4278_v3":"轩度的尾灯设计前卫且个性十足，造型独特的排气管更是增添了整车的运动感。",

            # 0818版本 度加版本
            "nc_dujia_2_v3":"这一幕被行车记录仪完整拍下，画面令人痛心不已。",
            "nc_dujia_4_v3":"究竟是什么原因导致这起悲剧发生。大家不妨在评论区分析分析。",
            "nc_dujia_6_v3":"雨天高速一脚油门轿车直接起飞，冲上护坡。近日，一段雨天高速路上。",
            "nc_dujia_1_v3":"特斯拉竟然正式登陆印度市场了。这消息一出，汽车圈简直炸锅。",

            # 0821版本 数字人
            "nc_xuange_v3":"十万预算女生第一台车选油车还是电车，听我的，想省钱直接干油车。",
            "nc_jinchen_v3":"新手小白选择豪车怎么不会吃亏，今天这一条视频带大家了解一下。",
            "nc_tangli_v3":"广汽丰田年终大促，一会到底凯美瑞换新价十二万九千八起购车可享厂家终身质保。",
            "nc_longyue_v3":"还在担心电车，夏天续航不足，那一定要来看看这台智己R四六。",
            "nc_nuoer_v3":"传奇一如既往典范，再度登场，奔驰s级超越所见。",
            "nc_ningmeng_v3":"端午愿你纵横四海，不负众望，好事接纵而来。",
            "nc_tianrui_v3":"你说你想要车况好，价格便宜的车，那你一定别乱跑，了解一下大连好车六幺八。",
            "nc_zhenxi_v3":"配置惊叹外形很赞，它就是国产自豪。比亚迪王朝汉L.",
            "nc_chaochao_v3":"为什么要上班，因为要还贷款，为什么要还贷款，因为花了钱。",
            "nc_pengpeng_v3":"宝子们赶紧行动起来吧，这波福利机不可失，失不再来抓紧抢购吧。",
        }

        # mapping = {
        #     "baidu_4189_152-6.wav": "nc_4189_v3",
        # }
        # self.prompt_mapping = {
        #     "nc_4189_v3":"备胎外挂的设计不仅方便了更换轮胎，更增添了一份越野的气息。",
        # } 
        self.mel_features = {}
        self.max_chars = {}
        for wav_name in mapping.keys():
            wav_path = self.path + wav_name
            samples, sr = load_audio(wav_path)
            
            assert sr == 24000, "sample rate hardcoded in server"
            wav_len = torch.tensor(len(samples),dtype=torch.int32,device="cuda")
            wav = torch.tensor(np.array([samples], dtype=np.float32), dtype=torch.float32, device="cuda")
            # self.reference_text = prompt_mapping[mapping[wav_name]] # "七速双离合变速器不仅平顺，还提升了燃油经济性。"
            ref_text = self.prompt_mapping[mapping[wav_name]]
            max_chars = int(len(ref_text.encode("utf-8")) / (wav_len / sr) * (22 - wav_len / sr))
            self.max_chars[mapping[wav_name]] = max_chars

            wav_len = wav_len.squeeze()
            assert wav.shape[0] == 1, "Only support batch size 1 for now."
            wav = wav[:, :wav_len]
            ref_rms = torch.sqrt(torch.mean(torch.square(wav)))
            if ref_rms < self.target_rms:
                wav = wav * self.target_rms / ref_rms
            if self.reference_sample_rate != self.target_audio_sample_rate:
                wav = self.resampler(wav)
            # wav = wav.to(self.device)
            self.mel_features[mapping[wav_name]] = self.compute_mel_fn(wav)

    def get_vocos_mel_spectrogram(self, waveform):
        mel = self.mel_stft(waveform)
        mel = mel.clamp(min=1e-5).log()
        return mel.transpose(1, 2)

    def forward_vocoder(self, mel):
        mel = mel.to(torch.float32).contiguous().cpu()
        input_tensor_0 = pb_utils.Tensor.from_dlpack("mel", to_dlpack(mel))

        inference_request = pb_utils.InferenceRequest(
            model_name="vocoder", requested_output_names=["waveform"], inputs=[input_tensor_0]
        )
        inference_response = inference_request.exec()
        if inference_response.has_error():
            raise pb_utils.TritonModelException(inference_response.error().message())
        else:
            waveform = pb_utils.get_output_tensor_by_name(inference_response, "waveform")
            waveform = torch.utils.dlpack.from_dlpack(waveform.to_dlpack()).cpu()

            return waveform

    def execute(self, requests):
        begin = time.time()
        
        (
            reference_text_list,
            target_text_list,
            reference_target_texts_list,
            estimated_reference_target_mel_len,
            reference_mel_len,
        ) = [], [], [], [], []
        mel_features_list = []
        merge = []
        if self.use_perf:
            torch.cuda.nvtx.range_push("preprocess")
        for request in requests:
            input_tensor = pb_utils.get_input_tensor_by_name(request,"input").as_numpy()
            input_tensors = json.loads(input_tensor[0][0])
            target_text = input_tensors['text']
            speakers = input_tensors['speaker']
            speed_factor = input_tensors['speed_factor']
            volume = input_tensors['volume']
            # userRequestId = input_tensors['userRequestId']
            
            if has_two_or_more_uppercase(target_text):
                local_speed = 0.9
            else:
                local_speed = 1.0

            if len(target_text.encode("utf-8")) < 10:
                local_speed = 0.3
            
            text_chunks = chunk_text(target_text, max_chars=self.max_chars[speakers])
            merge.append(len(text_chunks)) # eq: [1,1,3,4,1,1,1,1,1,1]
            for i, chunk in enumerate(text_chunks):
                text = self.prompt_mapping[speakers] + chunk
                reference_target_texts_list.append(text)

                if self.use_perf:
                    torch.cuda.nvtx.range_pop()

                # mel_features = self.mel_features[speakers]
                # mel_features_list.append(mel_features)
                mel_features_list.append(self.mel_features[speakers])
                
                reference_mel_len.append(self.mel_features[speakers].shape[1])
                estimated_reference_target_mel_len.append(
                    int(
                        # self.mel_features[speakers].shape[1] * (1 + len(target_text.encode("utf-8")) / len(reference_text.encode("utf-8")))
                        self.mel_features[speakers].shape[1] * (1 + len(chunk.encode("utf-8")) / len(self.prompt_mapping[speakers].encode("utf-8")) / local_speed)
                    )
                )

        max_seq_len = min(max(estimated_reference_target_mel_len), self.max_mel_len)

        # batch = len(requests)
        batch = len(mel_features_list)
        mel_features = torch.zeros((batch, max_seq_len, self.n_mel_channels), dtype=torch.float16).to(self.device)
        for i, mel in enumerate(mel_features_list):
            mel_features[i, : mel.shape[1], :] = mel

        reference_mel_len_tensor = torch.LongTensor(reference_mel_len).to(self.device)

        pinyin_list = convert_char_to_pinyin(reference_target_texts_list, polyphone=True)
        # print(pinyin_list)
        text_pad_sequence = list_str_to_idx(pinyin_list, self.vocab_char_map)

        for i, item in enumerate(text_pad_sequence):
            text_pad_sequence[i] = F.pad(
                item, (0, estimated_reference_target_mel_len[i] - len(item)), mode="constant", value=-1
            )
            text_pad_sequence[i] += 1  # WAR: 0 is reserved for padding token, hard coding in F5-TTS
        text_pad_sequence = pad_sequence(text_pad_sequence, padding_value=-1, batch_first=True).to(self.device)
        text_pad_sequence = F.pad(
            text_pad_sequence, (0, max_seq_len - text_pad_sequence.shape[1]), mode="constant", value=-1
        )
        if self.use_perf:
            torch.cuda.nvtx.range_pop()

        denoised, cost_time = self.model.sample(
            text_pad_sequence,
            mel_features,
            reference_mel_len_tensor,
            estimated_reference_target_mel_len,
            remove_input_padding=False,
            use_perf=self.use_perf,
        )
        if self.use_perf:
            torch.cuda.nvtx.range_push("vocoder")

        responses = []
        index = 0
        for i,num in enumerate(merge):  # batch # eq: [1,1,3,4,1,1,1,1,1,1]
            whole_audio = torch.tensor([], dtype=torch.float32)#.to(self.device)
            for j in range(num):
                ref_me_len = reference_mel_len[index]
                estimated_mel_len = estimated_reference_target_mel_len[index]
                denoised_one_item = denoised[index, ref_me_len:estimated_mel_len, :].unsqueeze(0).transpose(1, 2)
                audio = self.forward_vocoder(denoised_one_item)
                rms = torch.sqrt(torch.mean(torch.square(audio)))
                if rms < self.target_rms:
                    audio = audio * self.target_rms / rms
                whole_audio = torch.cat((whole_audio, audio), dim=1)
                index += 1
            
            # 后处理相关逻辑
            _, wav_data = audio_postprocess(audio = whole_audio.squeeze(),sr=self.target_audio_sample_rate, speed_factor=speed_factor)
            wav_data = pack_audio(BytesIO(), wav_data, self.target_audio_sample_rate, "wav").getvalue()
            wav = convert_wav_bytes_to_mp3_bytes(wav_data, volume=volume)
            data = base64.b64encode(wav).decode('utf-8')
            # audio = torch.tensor([[3.14]]) # 为统计正确的rtf，减少wav数据过大的影响，记得注释
            #audio = pb_utils.Tensor.from_dlpack("waveform", data)
            audio = pb_utils.Tensor("waveform", np.array([[data]], dtype=object))
            inference_response = pb_utils.InferenceResponse(output_tensors=[audio])
            responses.append(inference_response)
        if self.use_perf:
            torch.cuda.nvtx.range_pop()
        print("tritonserver time:", time.time()-begin)
        return responses
