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
    print('speed_factor',speed_factor)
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


def convert_wav_bytes_to_opus_bytes(wav_bytes, sample_rate=48000, bitrate="256k", volume=0):
    """
    将字节类型的WAV数据转换为字节类型的MP3数据
    :param wav_bytes: WAV音频的字节数据
    :return: MP3音频的字节数据
    """
    # log.info(f"convert_wav_bytes_to_opus_bytes")
    # 从WAV字节数据创建AudioSegment对象
    audio = AudioSegment.from_wav(io.BytesIO(wav_bytes))
    audio = audio + volume
    # 重新采样至指定的采样率（如果需要）
    if audio.frame_rate != sample_rate:
        audio = audio.set_frame_rate(sample_rate)
    # 创建一个BytesIO对象用于保存MP3数据
    mp3_buffer = io.BytesIO()
    # 导出到BytesIO对象
    # audio.export(mp3_buffer, format="opus", bitrate=bitrate)
    audio.export(
        mp3_buffer, format="opus", 
        bitrate=bitrate,
        parameters=[
            "-strict", "-2", 
            "-page_duration", "20",          # 分页时长
            # "-frame_duration", "20",         # Opus 帧时长
            # "-application", "audio",         # 优化模式（voip/audio）
            # "-vbr", "on",                    # 启用可变比特率
            # "-compression_level", "10"       # 最高压缩质量
        ]
    )    
    # 获取MP3的字节数据并重置缓冲区的位置以便重新读取
    mp3_bytes = mp3_buffer.getvalue()
    mp3_buffer.seek(0)
    return mp3_bytes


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
            # 0801
            "Aisyah.wav_0001556480_0001695040.wav":"Aisyah",
            "Arif.wav_0002947200_0003104640.wav":"Arif",
            "CJS.wav_0000491840_0000609920.wav":"CJS",
            "Dina_1.wav_0001499520_0001658240.wav":"Dina_1",
            "Faizal.wav_0001596160_0001772160.wav":"Faizal",
            "Insos.wav_0001302080_0001492800.wav":"Insos",
            "Lilah_2.wav_0002991360_0003125760.wav":"Lilah_2",
            "Majid.wav_0000000000_0000117120.wav":"Majid",
            "Maryam.wav_0000021120_0000148160.wav":"Maryam",
            "Muhaimin.wav_0000390080_0000497600.wav":"Muhaimin",
            "Murni.wav_0001168320_0001294720.wav":"Murni",
            "Nadia.wav_0003552320_0003683840.wav":"Nadia",
            "putri.wav_0000776960_0000960960.wav":"putri",
            "Saidah.wav_0000643520_0000775680.wav":"Saidah",
            "Shazrie.wav_0000395840_0000576320.wav":"Shazrie",
            "SHIM.wav_0000163520_0000288640.wav":"SHIM",
            "Tasha_1.wav_0000373120_0000498560.wav":"Tasha_1",

            # 0805
            "live_abangtaikungarage_20250731100122.wav_vocals.wav_0016005760_0016221760.wav":"live_abangtaikungarage",
            "live_autohavensupersto_20250731093123.wav_vocals.wav_0029376960_0029555840.wav":"live_autohavensupersto",
            "live_zatyjualkereta_20250731103552.wav_vocals.wav_0041131200_0041277760.wav":"live_zatyjualkereta",

            # 0812
            "live_ace.mistermotor_20250804160247.wav_vocals.wav_0000591680_0000747520.wav":"live_ace_mistermotor_1",
            "live_ace.mistermotor_20250805100007.wav_vocals.wav_0053512320_0053703360.wav":"live_ace_mistermotor_2",
            "live_e.maslive.centre_20250805144658.wav_vocals.wav_0049431680_0049562560.wav":"live_e_maslive_1",
            "live_e.maslive.centre_20250809120157.wav_vocals.wav_0040994880_0041145280.wav":"live_e_maslive_2",
            "live_proton.e.mas.kedah_20250810095637.wav_vocals.wav_0004096000_0004227200.wav":"live_proton",
            "live_protone.mas_sabah_20250809114047.wav_vocals.wav_0001949440_0002131200.wav":"live_protone",
            "live_protonemas_sabah_20250806130637.wav_vocals.wav_0059069120_0059206080.wav":"live_protonemas",
            "live_protonemasipohjlnkampar_20250805194627.wav_vocals.wav_0007383360_0007539520.wav":"live_protonemasipohjlnkampar",
            "live_protonemasipohjlnkuala_20250806221547.wav_vocals.wav_0039730240_0039858240.wav":"live_protonemasipohjlnkuala",
            "live_wpmotorsdnbhd_20250806105947.wav_vocals.wav_0056877120_0057009280.wav":"live_wpmotorsdnbhd",
        }
        self.prompt_mapping = {
            # 0801
            "Aisyah":"Siapa sebenarnya penjahat tu? Kalau ada yang belum baca novel trailer.",
            "Arif":"Whether you walking, working or doing gym, just put on your headphones.",
            "CJS":"Anda semua mesti pernah rasakan penakniah nak cari.",
            "Dina_1":"Kedrama ni memang jadi satu cara saya lari dari dunia sebenar.",
            "Faizal":"Saya rasa macam chef fro. Kalau korang belum cuba jadikan memasak sebagai hobi.",
            "Insos":"Tau, this is limited stock. Dan siapa beli Time Life ni saja dapat free gift.",
            "Lilah_2":"Cleaning up is the not so fun part but totally worth it.",
            "Majid":"Hai semua, selamat datang ke live kita hari ini.",
            "Maryam":"Hai semua dan selamat datang. Gembira sangat.",
            "Muhaimin":"sama ada kat phone, PC atau konsol.",
            "Murni":"Macam lobak merah, timun dan tau gen. Untuk rahsia yang power.",
            "Nadia":"Hiking really shock leh. Every time I go hiking.",
            "putri":"Halo Siti, Alhamdulillah aku baik, kamu sendiri gimana? Alhamdulillah aku juga baik.",
            "Saidah":"Semua ada cerita dia. Kadang, makan sorang-sorang pun pes.",
            "Shazrie":"Tapi ia macam satu pengalaman,suatu pengembaraan rasa yang penuh dengan cerita.",
            "SHIM":"Burung berkicau dan udara terasa segar sekali.",
            "Tasha_1":"ia cara saya untuk lepaskan stres, ceriakan hati.",

            # 0805
            "live_abangtaikungarage":"Eh, upah siap pemasangan dan kita belanja. Full check kereta abang. Haa, kita belanja. Full check kereta abang.",
            "live_autohavensupersto":"Okay, V-Cross 3.0. Ah, ini pun full on juga guys. CCM dia rendah aje.",
            "live_zatyjualkereta":"Boleh dong tu mana ada? Mana ada boleh dong?",

            # 0812
            "live_ace_mistermotor_1":"Haa, belum siap, belum siap. Tukar gear punya, handbrake, kita bermbuah juga.",
            "live_ace_mistermotor_2":"Ini tahun 2015 ni lah. Kereta memang luas lah. Siapa nak cari family kereta ni lah.",
            "live_e_maslive_1":"And then paling atas. Sebab apa guys? Sebab apa saya suka.",
            "live_e_maslive_2":"tadi juga event. Ada small talk lah. Daripada cas sini.",
            "live_proton":"Kami akan tambah lagi dengan lima ribu ringgit. Haa, so. ",
            "live_protone":"Okay, so kamu, kalau kamu tidak tahu apa tu V2L adapter? Okay, nanti saya akan explain. And then.",
            "live_protonemas":"luas faking lot di sini. Okay, so hujung minggu ini kami ada",
            "live_protonemasipohjlnkampar":"Nanti saya PM tepi untuk bagi tahu pasal details untuk 5K check-in tu.",
            "live_protonemasipohjlnkuala":"Okay, terus follow kita punya page untuk dapatkan informasi yang terkini.",
            "live_wpmotorsdnbhd":"Yang satu puan lima punya ada tak? Alright, cik. Encik.",
        }

        
        self.mel_features = {}
        for wav_name in mapping.keys():
            wav_path = self.path + wav_name
            samples, sr = load_audio(wav_path)
            assert sr == 24000, "sample rate hardcoded in server"
            wav_len = torch.tensor(len(samples),dtype=torch.int32,device="cuda")
            wav = torch.tensor(np.array([samples], dtype=np.float32), dtype=torch.float32, device="cuda")
            # self.reference_text = prompt_mapping[mapping[wav_name]] # "七速双离合变速器不仅平顺，还提升了燃油经济性。"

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
        if self.use_perf:
            torch.cuda.nvtx.range_push("preprocess")
        for request in requests:
            input_tensor = pb_utils.get_input_tensor_by_name(request,"input").as_numpy()
            input_tensors = json.loads(input_tensor[0][0])
            target_text = input_tensors['text']
            speakers = input_tensors['speaker']
            speed_factor = input_tensors['speed_factor']
            volume = input_tensors['volume']
            audio_type = input_tensors['audio_type']
            # userRequestId = input_tensors['userRequestId']

            local_speed = 0.95
            if len(target_text.encode("utf-8")) < 10:
                local_speed = 0.3
            
            text = self.prompt_mapping[speakers] + target_text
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
                    self.mel_features[speakers].shape[1] * (1 + len(target_text.encode("utf-8")) / len(self.prompt_mapping[speakers].encode("utf-8")) / local_speed)
                )
            )

        max_seq_len = min(max(estimated_reference_target_mel_len), self.max_mel_len)

        batch = len(requests)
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
        for i in range(batch):
            ref_me_len = reference_mel_len[i]
            estimated_mel_len = estimated_reference_target_mel_len[i]
            denoised_one_item = denoised[i, ref_me_len:estimated_mel_len, :].unsqueeze(0).transpose(1, 2)
            audio = self.forward_vocoder(denoised_one_item)
            rms = torch.sqrt(torch.mean(torch.square(audio)))
            if rms < self.target_rms:
                audio = audio * self.target_rms / rms
            
            # 后处理相关逻辑
            _, wav_data = audio_postprocess(audio = audio.squeeze(),sr=self.target_audio_sample_rate, speed_factor=speed_factor)
            wav_data = pack_audio(BytesIO(), wav_data, self.target_audio_sample_rate, "wav").getvalue()
            if audio_type == "opus":
                wav = convert_wav_bytes_to_opus_bytes(wav_data, volume=volume)
            else:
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
