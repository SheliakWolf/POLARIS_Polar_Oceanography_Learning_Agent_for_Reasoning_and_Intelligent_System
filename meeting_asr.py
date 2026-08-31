"""凌泽 腾讯云实时语音识别 V2（说话人分离）客户端。

签名 + WebSocket 接入腾讯云实时语音识别 V2，麦克风拾音，逐句落盘 transcript.jsonl。
依赖：websockets、pyaudio。密钥从 keys.json 的 TencentCloud 条目读取。
"""
import base64
import hashlib
import hmac
import json
import os
import random
import sys
import threading
import time
import urllib.parse
import uuid
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import config  # noqa: E402

ASR_HOST = "asr.cloud.tencent.com"
ENGINE = "16k_zh_en_speaker_2.0"   # 大模型2.0，自带说话人分离（声纹聚类）
SAMPLE_RATE = 16000
CHANNELS = 1
VOICE_FORMAT = 1                   # pcm
CHUNK_MS = 40                      # 每 40ms 发一次（1:1 实时率）
CHUNK_FRAMES = int(SAMPLE_RATE * CHUNK_MS / 1000)   # 640 帧 = 1280 字节

WAKE_WORDS = ("凌泽", "小泽")


def load_tencent_credentials():
    """从 keys.json 读取腾讯云 AppID / SecretId / SecretKey。"""
    with open(config.KEYS_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)
    for e in data:
        if e.get("name") == "TencentCloud":
            return {
                "appid": str(e.get("appid", "")).strip(),
                "secret_id": (e.get("secret_id") or "").strip(),
                "secret_key": (e.get("secret_key") or e.get("key") or "").strip(),
                "hotword_id": (e.get("hotword_id") or "").strip(),
            }
    raise RuntimeError("keys.json 中缺少 TencentCloud 配置")


def build_asr_url(appid, secret_id, secret_key, engine_model_type=ENGINE,
                  sentence_strategy=0, expired_seconds=3600, hotword_id=None):
    """按腾讯云实时语音识别 V2 的签名规则构造 wss URL。

    签名原文 = asr.cloud.tencent.com/asr/v2/{appid}? + 除 signature 外所有参数按字典序拼接
    签名值 = base64(HMAC-SHA1(SecretKey, 签名原文))，最后 urlencode 拼回 URL。
    """
    params = {
        "secretid": secret_id,
        "timestamp": str(int(time.time())),
        "expired": str(int(time.time()) + expired_seconds),
        "nonce": str(random.randint(0, 9999999999)),
        "engine_model_type": engine_model_type,
        "voice_id": str(uuid.uuid4()),
        "voice_format": str(VOICE_FORMAT),
        "needvad": "1",
        "sentence_strategy": str(sentence_strategy),
    }
    if hotword_id:
        params["hotword_id"] = str(hotword_id)
    sorted_items = sorted(params.items())
    query = "&".join("%s=%s" % (k, v) for k, v in sorted_items)
    sign_str = "%s/asr/v2/%s?%s" % (ASR_HOST, appid, query)
    signature = base64.b64encode(
        hmac.new(secret_key.encode("utf-8"), sign_str.encode("utf-8"), hashlib.sha1).digest()
    ).decode("utf-8")
    url = "wss://%s/asr/v2/%s?%s&signature=%s" % (
        ASR_HOST, appid, query, urllib.parse.quote(signature, safe="")
    )
    return url


def parse_result(text):
    """解析服务端 text JSON，返回 (code, message, sentences, final)。

    注意：V2 实际回包里 sentences 是对象，句列表在 sentences.sentence_list 下
    （每句含 sentence / sentence_type / sentence_id / speaker_id / start_time / end_time）。
    """
    data = json.loads(text)
    code = data.get("code", 0)
    message = data.get("message", "")
    sentences = data.get("sentences") or []
    if isinstance(sentences, dict):
        sentences = sentences.get("sentence_list") or []
    final = data.get("final", 0)
    return code, message, sentences, final


def push_transcript_to_server(local_path: Path, date_str: str) -> None:
    """把 transcript.jsonl 推送到服务器（方案 2：拾音脚本内嵌推送）。

    认证：优先 SSH 密钥（POLARIS_MEETING_KEY），否则密码（POLARIS_MEETING_PASSWORD，
    经 Windows SSH_ASKPASS 传）。失败静默，绝不打断拾音主循环。
    """
    host = (config.MEETING_PUSH_HOST or "").strip()
    if not host:
        return
    import subprocess
    import tempfile
    user = config.MEETING_PUSH_USER
    remote_base = (config.MEETING_PUSH_REMOTE or "~/POLARIS/data/meetings").rstrip("/")
    remote_dir = "%s/%s" % (remote_base, date_str)
    host_str = "%s@%s" % (user, host)
    opts = ["-o", "StrictHostKeyChecking=no", "-o", "UserKnownHostsFile=NUL",
            "-o", "ConnectTimeout=15"]
    env = dict(os.environ)
    askpass = None
    if config.MEETING_PUSH_KEY:
        opts += ["-i", config.MEETING_PUSH_KEY, "-o", "IdentitiesOnly=yes"]
    elif config.MEETING_PUSH_PASSWORD:
        fd, askpass = tempfile.mkstemp(suffix=".cmd")
        with os.fdopen(fd, "w") as f:
            f.write("@echo off\r\necho %s\r\n" % config.MEETING_PUSH_PASSWORD)
        env["SSH_ASKPASS"] = askpass
        env["SSH_ASKPASS_REQUIRE"] = "force"
        env["DISPLAY"] = ""
        opts += ["-o", "PreferredAuthentications=password", "-o", "PubkeyAuthentication=no"]
    try:
        # 先确保远端日期子目录存在（会议页尚未打开时可能未创建），再 scp 文件
        subprocess.run(["ssh"] + opts + [host_str, "mkdir", "-p", remote_dir],
                       env=env, check=False, timeout=20, capture_output=True)
        subprocess.run(["scp"] + opts + [str(local_path), host_str + ":" + remote_dir + "/"],
                       env=env, check=False, timeout=30, capture_output=True)
    except Exception:
        pass
    finally:
        if askpass:
            try:
                os.remove(askpass)
            except Exception:
                pass


class MeetingRecorder:
    """麦克风 -> 腾讯云 V2 -> transcript.jsonl 的拾音器。"""

    def __init__(self, meeting_dir, creds=None, engine_model_type=ENGINE,
                 sentence_strategy=0, verbose=True):
        self.meeting_dir = Path(meeting_dir)
        self.meeting_dir.mkdir(parents=True, exist_ok=True)
        self.creds = creds or load_tencent_credentials()
        self.hotword_id = (self.creds.get("hotword_id") or "").strip()
        self.engine_model_type = engine_model_type
        self.sentence_strategy = sentence_strategy
        self.verbose = verbose
        self.date_str = self.meeting_dir.name
        self.transcript_path = self.meeting_dir / "transcript.jsonl"
        self._written_ids = set()
        self._push_lock = threading.Lock()
        self._pa = None
        self._stream = None

    def _log(self, msg):
        if self.verbose:
            print(msg, flush=True)

    def _write_sentence(self, s):
        """只落盘定稿句（sentence_type==1），按 sentence_id 去重。"""
        sentence_id = s.get("sentence_id", -1)
        if sentence_id is None or sentence_id < 0 or sentence_id in self._written_ids:
            return
        if s.get("sentence_type") != 1:
            return
        self._written_ids.add(sentence_id)
        rec = {
            "speaker_id": s.get("speaker_id", -1),
            "sentence_id": sentence_id,
            "sentence": (s.get("sentence") or "").strip(),
            "start_time": s.get("start_time", 0),
            "end_time": s.get("end_time", 0),
            "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        with open(self.transcript_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + chr(10))
        self._push_transcript_async()

    def _push_transcript_async(self):
        """后台线程推送转写，避免阻塞拾音主循环；正在推送则跳过（下句再补）。"""
        if not config.MEETING_PUSH_HOST:
            return
        if self._push_lock.locked():
            return
        t = threading.Thread(target=self._push_guarded, daemon=True)
        t.start()

    def _push_guarded(self):
        with self._push_lock:
            push_transcript_to_server(self.transcript_path, self.date_str)

    def _handle_message(self, raw):
        if isinstance(raw, bytes):
            return
        try:
            code, message, sentences, final = parse_result(raw)
        except Exception as e:
            self._log("解析响应失败: %s | %s" % (e, str(raw)[:200]))
            return
        if code != 0:
            self._log("服务端错误 code=%s message=%s" % (code, message))
            return
        for s in sentences:
            self._write_sentence(s)
            if self.verbose and s.get("sentence_type") == 1:
                spk = s.get("speaker_id", -1)
                spk_txt = "发言人%d" % spk if (spk is not None and spk >= 0) else "识别中"
                self._log("[%s] %s" % (spk_txt, (s.get("sentence") or "").strip()))
        if final == 1:
            self._log("识别已结束（final=1）")

    def _open_mic(self):
        import pyaudio
        self._pa = pyaudio.PyAudio()
        self._stream = self._pa.open(
            format=pyaudio.paInt16,
            channels=CHANNELS,
            rate=SAMPLE_RATE,
            input=True,
            frames_per_buffer=CHUNK_FRAMES,
        )

    def _close_mic(self):
        try:
            if self._stream is not None:
                self._stream.stop_stream()
                self._stream.close()
        except Exception:
            pass
        try:
            if self._pa is not None:
                self._pa.terminate()
        except Exception:
            pass
        self._stream = None
        self._pa = None

    def run(self):
        """主入口：连接、录音、落盘。Ctrl+C 结束。"""
        url = build_asr_url(
            self.creds["appid"], self.creds["secret_id"], self.creds["secret_key"],
            engine_model_type=self.engine_model_type, sentence_strategy=self.sentence_strategy,
            hotword_id=self.hotword_id or None,
        )
        self._log("连接腾讯云实时语音识别 V2 ...")
        self._log("引擎=%s 分句策略=%s" % (self.engine_model_type, self.sentence_strategy))
        self._open_mic()
        try:
            self._run_sync(url)
        except KeyboardInterrupt:
            self._log("收到中断，正在结束识别 ...")
        finally:
            self._close_mic()

    def _drain_messages(self, ws, timeout=0.0):
        """读空服务端当前已到达的回包并逐条处理（连接关闭则抛 ConnectionClosed）。"""
        while True:
            try:
                msg = ws.recv(timeout=timeout)
            except TimeoutError:
                return
            self._handle_message(msg)

    def _run_sync(self, url):
        from websockets.sync.client import connect
        from websockets.exceptions import ConnectionClosed
        with connect(url, max_size=2 ** 24, open_timeout=20) as ws:
            self._log("已连接，开始录音（Ctrl+C 结束）")
            stream = self._stream
            try:
                # 连接后先读一次服务端可能立即下发的消息（如 code=4003 服务未开通 / 4004 未授权），
                # 否则第一个 send 会把这些错误吞成「no close frame received or sent」。
                self._drain_messages(ws, timeout=0.5)
                while True:
                    data = stream.read(CHUNK_FRAMES, exception_on_overflow=False)
                    ws.send(data)
                    self._drain_messages(ws, timeout=0.0)
            except KeyboardInterrupt:
                try:
                    ws.send(json.dumps({"type": "end"}))
                    deadline = time.time() + 3
                    while time.time() < deadline:
                        try:
                            msg = ws.recv(timeout=0.3)
                        except TimeoutError:
                            break
                        except ConnectionClosed:
                            break
                        self._handle_message(msg)
                except Exception:
                    pass
                self._log("已发送结束信号")
            except ConnectionClosed as e:
                self._log("连接已断开: %s" % e)


if __name__ == "__main__":
    print(build_asr_url(*load_tencent_credentials().values()))