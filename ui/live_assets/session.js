const SOCKET = "wss://generativelanguage.googleapis.com/ws/" +
  "google.ai.generativelanguage.v1beta.GenerativeService.BidiGenerateContentConstrained";

// Average native-rate samples into 16 kHz mono PCM, then send 20 ms chunks.
const capture = `
class MicrophonePCM extends AudioWorkletProcessor {
  constructor() {
    super();
    this.chunk = new ArrayBuffer(640);
    this.pcm = new DataView(this.chunk);
    this.offset = this.clock = this.sum = this.samples = 0;
  }
  process(inputs) {
    for (const sample of inputs[0]?.[0] ?? []) {
      this.sum += sample;
      this.samples++;
      this.clock += 16000;
      if (this.clock < sampleRate) continue;
      this.clock -= sampleRate;
      const value = Math.max(-1, Math.min(1, this.sum / this.samples));
      this.pcm.setInt16(this.offset, value * (value < 0 ? 32768 : 32767), true);
      this.sum = this.samples = 0;
      this.offset += 2;
      if (this.offset === this.chunk.byteLength) {
        this.port.postMessage(this.chunk, [this.chunk]);
        this.chunk = new ArrayBuffer(640);
        this.pcm = new DataView(this.chunk);
        this.offset = 0;
      }
    }
    return true;
  }
}
registerProcessor("microphone-pcm", MicrophonePCM);
`;

export default function ({ parentElement, data }) {
  const mic = parentElement.querySelector(".mic");
  const end = parentElement.querySelector(".end");
  const status = parentElement.querySelector(".status");
  const transcript = parentElement.querySelector(".transcript");

  // A Streamlit rerun can render the same component with the same one-use token.
  if (mic.sessionCleanup) return mic.sessionCleanup;

  let socket;
  let ready = false;
  let ended = false;
  let audio;
  let worklet;
  let stream;
  let source;
  let recorder;
  let captureVersion = 0;
  let sentAudio = false;
  let playbackTime = 0;
  let newReply = true;
  const playing = new Set();

  function send(message) {
    if (socket?.readyState === WebSocket.OPEN) socket.send(JSON.stringify(message));
  }

  function stopPlayback() {
    for (const node of playing) node.stop();
    playing.clear();
    playbackTime = 0;
  }

  function stopMic(flush = true) {
    captureVersion++;
    stream?.getTracks().forEach(track => track.stop());
    source?.disconnect();
    if (recorder) {
      recorder.port.onmessage = null;
      recorder.disconnect();
    }
    source = recorder = stream = null;
    if (flush && sentAudio) send({ realtimeInput: { audioStreamEnd: true } });
    sentAudio = false;
    mic.setAttribute("aria-pressed", "false");
    mic.textContent = "Turn on microphone";
    mic.disabled = !ready;
  }

  function finish(message) {
    if (ended) return;
    ended = true;
    ready = false;
    clearTimeout(connectionTimeout);
    stopMic(false);
    stopPlayback();
    if (audio && audio.state !== "closed") void audio.close().catch(() => {});
    socket?.close();
    end.disabled = true;
    status.textContent = message;
  }

  async function toggleMic() {
    if (stream) {
      stopMic();
      status.textContent = "Microphone off";
      return;
    }
    if (!navigator.mediaDevices?.getUserMedia || !window.AudioContext) {
      status.textContent = "Microphone access requires localhost or HTTPS and a supported browser.";
      return;
    }
    const version = ++captureVersion;
    mic.disabled = true;
    status.textContent = "Waiting for microphone permission…";
    try {
      audio ??= new AudioContext();
      await audio.resume();
      if (!ready || version !== captureVersion) return;
      const input = await navigator.mediaDevices.getUserMedia({
        audio: { echoCancellation: true, noiseSuppression: true },
      });
      if (!ready || version !== captureVersion) {
        input.getTracks().forEach(track => track.stop());
        return;
      }
      stream = input;
      if (!worklet) {
        const url = URL.createObjectURL(new Blob([capture], { type: "text/javascript" }));
        try {
          worklet = audio.audioWorklet.addModule(url);
          await worklet;
        } catch (error) {
          worklet = null;
          throw error;
        } finally {
          URL.revokeObjectURL(url);
        }
      } else {
        await worklet;
      }
      if (!ready || version !== captureVersion) return;
      source = audio.createMediaStreamSource(input);
      recorder = new AudioWorkletNode(audio, "microphone-pcm", { numberOfOutputs: 0 });
      recorder.port.onmessage = ({ data: chunk }) => {
        if (!ready || version !== captureVersion) return;
        if (socket.bufferedAmount > 65536) {
          finish("The connection could not keep up. Connect again to retry.");
          return;
        }
        const encoded = btoa(String.fromCharCode(...new Uint8Array(chunk)));
        send({ realtimeInput: { audio: { mimeType: "audio/pcm;rate=16000", data: encoded } } });
        sentAudio = true;
      };
      source.connect(recorder);
      input.getAudioTracks()[0].onended = () => {
        stopMic();
        status.textContent = "Microphone disconnected";
      };
      mic.setAttribute("aria-pressed", "true");
      mic.textContent = "Turn off microphone";
      mic.disabled = false;
      status.textContent = "Microphone on · Ask a question about your review";
    } catch (error) {
      if (!ready || version !== captureVersion) return;
      stopMic();
      status.textContent = error.name === "NotAllowedError"
        ? "Allow microphone access in your browser and try again."
        : "Could not start the microphone. Check your input device and try again.";
    }
  }

  function playAudio({ data: encoded, mimeType }) {
    if (!audio || !mimeType?.startsWith("audio/pcm") || !encoded) return;
    const rate = Number(/rate=(\d+)/.exec(mimeType)?.[1] ?? 24000);
    const bytes = Uint8Array.from(atob(encoded), char => char.charCodeAt(0));
    const pcm = new DataView(bytes.buffer);
    const samples = bytes.length >> 1;
    if (!samples) return;
    const buffer = audio.createBuffer(1, samples, rate);
    const output = buffer.getChannelData(0);
    for (let i = 0; i < samples; i++) output[i] = pcm.getInt16(i * 2, true) / 32768;
    const node = audio.createBufferSource();
    node.buffer = buffer;
    node.connect(audio.destination);
    node.onended = () => playing.delete(node);
    playing.add(node);
    playbackTime = Math.max(playbackTime, audio.currentTime + 0.03);
    node.start(playbackTime);
    playbackTime += buffer.duration;
  }

  end.disabled = false;
  status.textContent = "Connecting to Gemini Live…";
  const connectionTimeout = setTimeout(() => finish("Connecting timed out. Try again."), 20000);
  const url = new URL(SOCKET);
  url.searchParams.set("access_token", data.token);
  socket = new WebSocket(url);
  socket.binaryType = "arraybuffer";
  socket.onopen = () => send({ setup: { model: data.model } });
  socket.onmessage = ({ data: wire }) => {
    if (ended) return;
    try {
      const message = JSON.parse(typeof wire === "string" ? wire : new TextDecoder().decode(wire));
      if (message.setupComplete) {
        clearTimeout(connectionTimeout);
        ready = true;
        mic.disabled = false;
        status.textContent = "Connected · Microphone off";
      }
      if (message.error) finish("Gemini Live could not continue. Connect again to retry.");
      const content = message.serverContent;
      if (!content) return;
      if (content.interrupted) stopPlayback();
      const text = content.outputTranscription?.text;
      if (text) {
        transcript.textContent = ((newReply ? "" : transcript.textContent) + text).slice(-4000);
        transcript.hidden = false;
        newReply = false;
      }
      if (!content.interrupted) {
        for (const part of content.modelTurn?.parts ?? []) {
          if (part.inlineData) playAudio(part.inlineData);
        }
      }
      if (content.turnComplete) newReply = true;
    } catch {
      finish("Gemini Live returned an unreadable message. Connect again to retry.");
    }
  };
  socket.onclose = () => finish(ready
    ? "Session disconnected. Connect again to continue."
    : "Gemini Live could not connect. Try again.");

  mic.onclick = toggleMic;
  end.onclick = () => finish("Session ended");
  const expander = parentElement.host?.closest("details") ?? parentElement.closest?.("details");
  const closeWhenCollapsed = () => {
    if (!expander.open) finish("Session ended when the panel closed.");
  };
  expander?.addEventListener("toggle", closeWhenCollapsed);
  const closeWhenHidden = () => {
    if (document.hidden) finish("Session ended when you left this tab.");
  };
  document.addEventListener("visibilitychange", closeWhenHidden);
  mic.sessionCleanup = () => {
    expander?.removeEventListener("toggle", closeWhenCollapsed);
    document.removeEventListener("visibilitychange", closeWhenHidden);
    finish("Session ended");
  };
  return mic.sessionCleanup;
}
