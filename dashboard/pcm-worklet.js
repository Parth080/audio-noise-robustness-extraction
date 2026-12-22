class PcmRecorder extends AudioWorkletProcessor {
  constructor(options) {
    super();
    this.limit = Math.floor(sampleRate * options.processorOptions.seconds);
    this.recorded = 0;
    this.used = 0;
    this.buffer = new Float32Array(2048);
    this.active = true;
    this.port.onmessage = () => this.finish();
  }

  finish() {
    if (!this.active) return;
    this.active = false;
    this.flush();
    this.port.postMessage({ end: true });
  }

  flush() {
    if (!this.used) return;
    const samples = this.buffer.slice(0, this.used);
    this.port.postMessage({ samples }, [samples.buffer]);
    this.used = 0;
  }

  process(inputs) {
    const channel = inputs[0]?.[0];
    if (!this.active || !channel) return true;
    for (const sample of channel) {
      this.buffer[this.used++] = sample;
      this.recorded++;
      if (this.used === this.buffer.length) this.flush();
      if (this.recorded === this.limit) {
        this.finish();
        break;
      }
    }
    return true;
  }
}

registerProcessor('pcm-recorder', PcmRecorder);
